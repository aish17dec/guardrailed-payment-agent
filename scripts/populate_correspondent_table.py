"""
Populate the correspondent-banking-lookup DynamoDB table with synthetic
BIC -> intermediary agent mappings.

Prerequisites:
  1. Table must already exist (partition key: creditor_agent_bic, type String).
  2. AWS CLI credentials configured (same profile used for S3/IAM).
  3. boto3 installed: pip install boto3 --break-system-packages

This uses the same BIC pool as generate_dataset.py, so the payloads
generated for the synthetic ISO 20022 dataset will resolve against this
table -- except for two BICs left deliberately unmapped, to produce
genuine no_match_found cases for testing the escalation path described
in SOP-014 and SOP-017.
"""

import os

import boto3
from datetime import datetime, timezone

TABLE_NAME = os.environ.get("CORRESPONDENT_TABLE", "correspondent-banking-lookup")

# Synthetic mappings. Two BICs (UBSWCHZH80A, ANZBAU3MXXX) are deliberately
# left out -- any exception routing to one of these should hit
# check_correspondent_table's no_match_found path, per SOP-014 / SOP-017.
MAPPINGS = [
    {"creditor_agent_bic": "HDFCINBBXXX", "intermediary_bic": "CITIUS33XXX", "bank_name": "HDFC Bank Ltd (synthetic)"},
    {"creditor_agent_bic": "CHASUS33XXX", "intermediary_bic": "DEUTDEFFXXX", "bank_name": "JPMorgan Chase (synthetic)"},
    {"creditor_agent_bic": "DEUTDEFFXXX", "intermediary_bic": "BARCGB22XXX", "bank_name": "Deutsche Bank AG (synthetic)"},
    {"creditor_agent_bic": "BARCGB22XXX", "intermediary_bic": "HSBCHKHHXXX", "bank_name": "Barclays Bank PLC (synthetic)"},
    {"creditor_agent_bic": "SBININBBXXX", "intermediary_bic": "CITIUS33XXX", "bank_name": "State Bank of India (synthetic)"},
    {"creditor_agent_bic": "CITIUS33XXX", "intermediary_bic": "DEUTDEFFXXX", "bank_name": "Citibank NA (synthetic)"},
    {"creditor_agent_bic": "HSBCHKHHXXX", "intermediary_bic": "BNPAFRPPXXX", "bank_name": "HSBC Hong Kong (synthetic)"},
    {"creditor_agent_bic": "BNPAFRPPXXX", "intermediary_bic": "DEUTDEFFXXX", "bank_name": "BNP Paribas SA (synthetic)"},
    # UBSWCHZH80A -- intentionally omitted (no_match_found test case)
    # ANZBAU3MXXX -- intentionally omitted (no_match_found test case)
]


def main():
    dynamodb = boto3.resource("dynamodb")
    table = dynamodb.Table(TABLE_NAME)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for entry in MAPPINGS:
        table.put_item(Item={
            "creditor_agent_bic": entry["creditor_agent_bic"],
            "intermediary_bic": entry["intermediary_bic"],
            "bank_name": entry["bank_name"],
            "status": "active",
            "last_updated": now,
        })
        print(f"Inserted: {entry['creditor_agent_bic']} -> {entry['intermediary_bic']}")

    print(f"\nDone. {len(MAPPINGS)} mappings inserted into {TABLE_NAME}.")
    print("Deliberately unmapped (no_match_found test cases): UBSWCHZH80A, ANZBAU3MXXX")


if __name__ == "__main__":
    main()
