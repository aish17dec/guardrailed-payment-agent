"""Tool 1: check_correspondent_table

Input : creditor_agent_bic
Output: resolution, intermediary_agent, confidence
Resolves routing / missing-intermediary exceptions from the synthetic BIC table.
"""
from tool_common import (clean_bic, intermediary_of, is_active, log, lookup_bic,
                         require, unwrap)


def lambda_handler(event, context=None):
    params = unwrap(event)
    require(params, "creditor_agent_bic")

    bic = clean_bic(params["creditor_agent_bic"])
    if bic is None:
        log("check_correspondent_table", resolution="INVALID_BIC")
        return {"resolution": "INVALID_BIC", "intermediary_agent": None, "confidence": "low"}

    item, match = lookup_bic(bic)
    if item is None:
        result = {"resolution": "NOT_FOUND", "intermediary_agent": None, "confidence": "low"}
    elif not is_active(item):
        result = {"resolution": "INACTIVE", "intermediary_agent": None,
                  "confidence": "high" if match == "exact" else "medium"}
    else:
        intermediary = intermediary_of(item)
        result = {
            # DIRECT = institution is reachable without an intermediary.
            "resolution": "RESOLVED" if intermediary else "DIRECT",
            "intermediary_agent": intermediary or None,
            "confidence": "high" if match == "exact" else "medium",
        }

    log("check_correspondent_table", resolution=result["resolution"], match=match)
    return result
