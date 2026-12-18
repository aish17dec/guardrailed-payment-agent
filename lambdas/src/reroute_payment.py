"""Tool 4: reroute_payment

Input : payment_id, intermediary_agent
Output: status, new_route (+ reason when REJECTED)
Simulated re-submission via a corrected route. Idempotent: Step Functions
retries ExecuteAction up to twice, so a repeated call must not re-submit.
Idempotency record is a conditional put on key "REROUTE#<payment_id>".
"""
import hashlib
import os
import re
from datetime import datetime, timezone

from tool_common import (KEY_ATTR, ToolInputError, clean_bic, error_code, get_table,
                         is_active, log, lookup_bic, require, unwrap)

PAYMENT_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,35}$")  # ISO 20022 Max35Text-style
PERSIST = os.environ.get("PERSIST_REROUTES", "true").lower() == "true"


def _rejected(reason):
    return {"status": "REJECTED", "new_route": None, "reason": reason}


def lambda_handler(event, context=None):
    params = unwrap(event)
    require(params, "payment_id", "intermediary_agent")

    payment_id = params["payment_id"]
    if not isinstance(payment_id, str) or not PAYMENT_ID_RE.match(payment_id):
        raise ToolInputError("payment_id is malformed")

    intermediary = clean_bic(params["intermediary_agent"])
    if intermediary is None:
        log("reroute_payment", status="REJECTED", cause="invalid_bic")
        return _rejected("intermediary_agent is not a well-formed BIC")

    # Intermediaries may have no row of their own (table is keyed on creditor
    # agents), so only reject if a row exists and is marked inactive.
    item, _ = lookup_bic(intermediary)
    if item is not None and not is_active(item):
        log("reroute_payment", status="REJECTED", cause="inactive")
        return _rejected("intermediary_agent is inactive")

    route_id = hashlib.sha256(f"{payment_id}|{intermediary}".encode()).hexdigest()[:16]
    new_route = {
        "route_id": route_id,
        "intermediary_agent": intermediary,
        "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if PERSIST:
        table = get_table()
        key = f"REROUTE#{payment_id}"
        try:
            table.put_item(
                Item={KEY_ATTR: key, "route_id": route_id,
                      "intermediary_agent": intermediary,
                      "submitted_at": new_route["submitted_at"]},
                ConditionExpression="attribute_not_exists(#k)",
                ExpressionAttributeNames={"#k": KEY_ATTR},
            )
        except Exception as exc:  # botocore ClientError
            if error_code(exc) != "ConditionalCheckFailedException":
                raise
            existing = table.get_item(Key={KEY_ATTR: key}).get("Item", {})
            if existing.get("intermediary_agent") == intermediary:
                log("reroute_payment", status="ALREADY_REROUTED")
                return {"status": "ALREADY_REROUTED",
                        "new_route": {"route_id": existing.get("route_id"),
                                      "intermediary_agent": intermediary,
                                      "submitted_at": existing.get("submitted_at")}}
            log("reroute_payment", status="REJECTED", cause="conflicting_reroute")
            return _rejected("payment already rerouted via a different intermediary")

    log("reroute_payment", status="REROUTED")
    return {"status": "REROUTED", "new_route": new_route}
