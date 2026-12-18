"""Shared helpers for the four remediation-tool Lambdas.

Design rules (see docs/design.md):
  * Tools are plain, deterministic code -- no Bedrock access, no model calls.
  * Business outcomes (BIC not found, route invalid) are returned as data.
  * Malformed / out-of-policy input raises ToolInputError, which the Step
    Functions Catch block routes to EscalateToHuman.
"""
import json
import logging
import os
import re
from decimal import Decimal, InvalidOperation

logger = logging.getLogger()
logger.setLevel(logging.INFO)

# ISO 9362: 4 letters (institution) + 2 letters (country) + 2 alnum (location)
# + optional 3 alnum (branch). Table keys are stored in 11-character form.
BIC_RE = re.compile(r"^[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}([A-Z0-9]{3})?$")

TABLE_NAME = os.environ.get("CORRESPONDENT_TABLE", "correspondent-banking-lookup")
# Partition-key attribute of the table (string, holds the 11-character BIC).
KEY_ATTR = os.environ.get("KEY_ATTRIBUTE", "creditor_agent_bic")
# Attribute holding the intermediary BIC for a creditor agent.
INTERMEDIARY_ATTR = os.environ.get("INTERMEDIARY_ATTRIBUTE", "intermediary_bic")


class ToolInputError(Exception):
    """Input is missing, malformed, or violates tool policy -> human escalation."""


def log(event_name, **fields):
    """Structured log line. Never pass payload values, account numbers or names."""
    logger.info(json.dumps({"event": event_name, **fields}, default=str))


def unwrap(event):
    """Accept either the bare parameters or the agent's {"action", "parameters"} envelope."""
    if not isinstance(event, dict):
        raise ToolInputError("event must be a JSON object")
    params = event.get("parameters", event)
    if not isinstance(params, dict):
        raise ToolInputError("'parameters' must be a JSON object")
    return params


def require(params, *names):
    missing = [n for n in names if params.get(n) in (None, "")]
    if missing:
        raise ToolInputError(f"missing required parameter(s): {', '.join(missing)}")


def clean_bic(value):
    """Return the upper-cased BIC, or None if it is not a well-formed BIC."""
    if not isinstance(value, str):
        return None
    bic = value.strip().upper()
    return bic if BIC_RE.match(bic) else None


def to_bic11(bic):
    return bic if len(bic) == 11 else bic + "XXX"


def parse_amount(value):
    """Parse a monetary amount to Decimal; reject bool/NaN/inf/non-numeric."""
    if isinstance(value, bool):
        raise ToolInputError("amount must be numeric")
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ToolInputError("amount must be numeric")
    if not amount.is_finite():
        raise ToolInputError("amount must be finite")
    return amount


_table = None


def get_table():
    """Lazy DynamoDB handle, reused across warm invocations (patched in tests)."""
    global _table
    if _table is None:
        import boto3
        _table = boto3.resource("dynamodb").Table(TABLE_NAME)
    return _table


def lookup_bic(bic):
    """Find an institution record for a well-formed BIC.

    Returns (item, match) where match is "exact" (same 11-char key) or
    "primary_office" (fell back to BIC8 + 'XXX'), or (None, None).
    """
    table = get_table()
    key = to_bic11(bic)
    item = table.get_item(Key={KEY_ATTR: key}).get("Item")
    if item:
        return item, "exact"
    primary = bic[:8] + "XXX"
    if primary != key:
        item = table.get_item(Key={KEY_ATTR: primary}).get("Item")
        if item:
            return item, "primary_office"
    return None, None


def intermediary_of(item):
    return item.get(INTERMEDIARY_ATTR) or None


def is_active(item):
    return str(item.get("status", "ACTIVE")).upper() == "ACTIVE"


def error_code(exc):
    return getattr(exc, "response", {}).get("Error", {}).get("Code")
