"""Tool 2: validate_routing

Input : debtor_agt, creditor_agt, amount
Output: valid (bool), notes (list[str])
Deterministic end-to-end sanity check of a proposed routing path.
"""
import os
from decimal import Decimal

from tool_common import (clean_bic, intermediary_of, is_active, log, lookup_bic,
                         parse_amount, require, unwrap)

MAX_AMOUNT = Decimal(os.environ.get("MAX_ROUTING_AMOUNT", "10000000"))


def lambda_handler(event, context=None):
    params = unwrap(event)
    require(params, "debtor_agt", "creditor_agt", "amount")

    notes = []
    debtor = clean_bic(params["debtor_agt"])
    creditor = clean_bic(params["creditor_agt"])
    amount = parse_amount(params["amount"])

    if debtor is None:
        notes.append("debtor_agt is not a well-formed BIC")
    if creditor is None:
        notes.append("creditor_agt is not a well-formed BIC")
    if debtor and creditor and debtor[:8] == creditor[:8]:
        notes.append("debtor_agt and creditor_agt are the same institution")
    if amount <= 0:
        notes.append("amount must be greater than zero")
    elif amount > MAX_AMOUNT:
        notes.append(f"amount exceeds automated routing limit of {MAX_AMOUNT}")

    if creditor:
        item, _ = lookup_bic(creditor)
        if item is None:
            notes.append("creditor_agt is not registered in the correspondent table")
        elif not is_active(item):
            notes.append("creditor_agt is inactive")
        else:
            raw_intermediary = intermediary_of(item)
            if raw_intermediary:
                imd = clean_bic(raw_intermediary)
                if imd is None:
                    notes.append("registered intermediary is not a well-formed BIC")
                elif imd[:8] in {(debtor or "")[:8], creditor[:8]}:
                    notes.append("intermediary duplicates debtor or creditor agent")
                else:
                    # The table is keyed on creditor agents, so an intermediary
                    # may have no row of its own; only reject if it is marked inactive.
                    imd_item, _ = lookup_bic(imd)
                    if imd_item is not None and not is_active(imd_item):
                        notes.append("intermediary is inactive")

    valid = not notes
    log("validate_routing", valid=valid, issue_count=len(notes))
    return {"valid": valid, "notes": notes or ["routing path validated"]}
