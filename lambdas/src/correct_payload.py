"""Tool 3: correct_payload

Input : field_name, proposed_value  (+ optional `payload`, injected by the state machine)
Output: updated_payload
Applies ONE validated field-level correction. Only allow-listed, non-monetary
fields can be changed; anything else raises ToolInputError -> human escalation.

NOTE: FIELD_RULES paths must match the JSON structure emitted by your synthetic
dataset generator. Adjust the dotted paths if your schema differs.
"""
import copy
import os
import re

from tool_common import ToolInputError, clean_bic, log, require, unwrap

IBAN_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}$")
CURRENCIES = set(os.environ.get(
    "ALLOWED_CURRENCIES",
    "USD,EUR,GBP,JPY,CHF,CAD,AUD,NZD,SGD,HKD,CNY,INR,AED,SEK,NOK,DKK,ZAR,MXN,BRL",
).split(","))


def _bic(value):
    bic = clean_bic(value)
    if bic is None:
        raise ToolInputError("proposed_value is not a well-formed BIC")
    return bic


def _iban(value):
    if not isinstance(value, str):
        raise ToolInputError("proposed_value is not a valid IBAN")
    iban = re.sub(r"\s+", "", value).upper()
    if not IBAN_RE.match(iban):
        raise ToolInputError("proposed_value is not a valid IBAN")
    rearranged = iban[4:] + iban[:4]
    digits = "".join(str(int(c, 36)) for c in rearranged)  # A=10 ... Z=35
    if int(digits) % 97 != 1:
        raise ToolInputError("proposed_value fails IBAN checksum")
    return iban


def _currency(value):
    ccy = value.strip().upper() if isinstance(value, str) else ""
    if ccy not in CURRENCIES:
        raise ToolInputError("proposed_value is not an allowed ISO 4217 currency")
    return ccy


# Allow-list: field path -> validator/normaliser. Amount values, debtor
# details and free-text fields (injection surface) are deliberately absent.
FIELD_RULES = {
    "CdtTrfTxInf.CdtrAgt.FinInstnId.BICFI": _bic,
    "CdtTrfTxInf.IntrmyAgt1.FinInstnId.BICFI": _bic,
    "CdtTrfTxInf.CdtrAcct.Id.IBAN": _iban,
    "CdtTrfTxInf.IntrBkSttlmAmt.Ccy": _currency,
}


def _set_path(doc, dotted_path, value):
    node = doc
    *parents, leaf = dotted_path.split(".")
    for key in parents:
        child = node.get(key)
        if child is None:
            child = node[key] = {}
        elif not isinstance(child, dict):
            raise ToolInputError("payload structure conflicts with target field path")
        node = child
    node[leaf] = value


def lambda_handler(event, context=None):
    params = unwrap(event)
    require(params, "field_name", "proposed_value")

    field = params["field_name"]
    validator = FIELD_RULES.get(field) if isinstance(field, str) else None
    if validator is None:
        raise ToolInputError("field_name is not an allow-listed correctable field")

    value = validator(params["proposed_value"])

    payload = params.get("payload")
    if payload is not None and not isinstance(payload, dict):
        raise ToolInputError("payload must be a JSON object")
    updated = copy.deepcopy(payload) if payload else {}
    _set_path(updated, field, value)

    # Log the field path only -- values may be account identifiers.
    log("correct_payload", field=field, had_payload=payload is not None)
    return {"updated_payload": updated}
