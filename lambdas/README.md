# Remediation-tool Lambdas

| Lambda | Input | Output |
|---|---|---|
| check_correspondent_table | creditor_agent_bic | resolution, intermediary_agent, confidence |
| validate_routing | debtor_agt, creditor_agt, amount | valid, notes |
| correct_payload | field_name, proposed_value, (payload) | updated_payload |
| reroute_payment | payment_id, intermediary_agent | status, new_route |

## Deploy (SAM)
    sam build && sam deploy --guided
Uses your existing DynamoDB table (parameter `CorrespondentTableName`); nothing is
created or seeded. `../scripts/populate_correspondent_table.py` seeds a synthetic table for fresh accounts.
`PersistReroutes` defaults to false so reroute_payment does not write into your table.

## Test locally (no AWS needed)
    python -m unittest discover -s tests -v

## Behaviour contract
- Bad business outcomes (BIC not found, route invalid) are returned as data.
- Malformed or out-of-policy input raises `ToolInputError`; the state machine's
  Catch block on ExecuteAction should route it to EscalateToHuman.
- In the state machine, pass `$.decision.parameters` to the tool. For
  correct_payload also add the original payload, e.g. Parameters:
  `{"field_name.$": "$.decision.parameters.field_name",
    "proposed_value.$": "$.decision.parameters.proposed_value",
    "payload.$": "$.event"}`.
- The table (default name `correspondent-banking-lookup`) is keyed on `creditor_agent_bic` (11-character BIC);
  intermediaries need not have their own row. `REROUTE#<payment_id>` rows are idempotency records.
