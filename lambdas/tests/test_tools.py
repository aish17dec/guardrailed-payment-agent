import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import tool_common  # noqa: E402
import check_correspondent_table as t1  # noqa: E402
import validate_routing as t2  # noqa: E402
import correct_payload as t3  # noqa: E402
import reroute_payment as t4  # noqa: E402
from tool_common import ToolInputError  # noqa: E402


class _CondFail(Exception):
    response = {"Error": {"Code": "ConditionalCheckFailedException"}}


class FakeTable:
    def __init__(self, items):
        self.items = {i["creditor_agent_bic"]: dict(i) for i in items}

    def get_item(self, Key):
        item = self.items.get(Key["creditor_agent_bic"])
        return {"Item": dict(item)} if item else {}

    def put_item(self, Item, ConditionExpression=None, ExpressionAttributeNames=None):
        if ConditionExpression and Item["creditor_agent_bic"] in self.items:
            raise _CondFail()
        self.items[Item["creditor_agent_bic"]] = dict(Item)


SEED = [
    {"creditor_agent_bic": "SYNTUS33XXX", "status": "active"},
    {"creditor_agent_bic": "SYNTGB2LXXX", "status": "active"},
    {"creditor_agent_bic": "SYNTINBBXXX", "status": "active", "intermediary_bic": "SYNTUS33XXX"},
    {"creditor_agent_bic": "SYNTAEADXXX", "status": "inactive", "intermediary_bic": "SYNTGB2LXXX"},
]


class Base(unittest.TestCase):
    def setUp(self):
        self.table = FakeTable(SEED)
        p = mock.patch.object(tool_common, "get_table", return_value=self.table)
        p.start()
        self.addCleanup(p.stop)
        p2 = mock.patch.object(t4, "get_table", return_value=self.table)
        p2.start()
        self.addCleanup(p2.stop)


class TestCheckCorrespondent(Base):
    def test_resolved_exact(self):
        r = t1.lambda_handler({"creditor_agent_bic": "syntinbbxxx"})
        self.assertEqual(r, {"resolution": "RESOLVED", "intermediary_agent": "SYNTUS33XXX", "confidence": "high"})

    def test_bic8_falls_back_to_primary_office(self):
        r = t1.lambda_handler({"creditor_agent_bic": "SYNTINBB"})
        self.assertEqual(r["resolution"], "RESOLVED")

    def test_branch_fallback_is_medium(self):
        r = t1.lambda_handler({"creditor_agent_bic": "SYNTINBB123"})
        self.assertEqual((r["resolution"], r["confidence"]), ("RESOLVED", "medium"))

    def test_direct_inactive_notfound_invalid(self):
        self.assertEqual(t1.lambda_handler({"creditor_agent_bic": "SYNTGB2L"})["resolution"], "DIRECT")
        self.assertEqual(t1.lambda_handler({"creditor_agent_bic": "SYNTAEAD"})["resolution"], "INACTIVE")
        self.assertEqual(t1.lambda_handler({"creditor_agent_bic": "NOPEUS33"})["resolution"], "NOT_FOUND")
        self.assertEqual(t1.lambda_handler({"creditor_agent_bic": "12"})["resolution"], "INVALID_BIC")

    def test_missing_param_and_envelope(self):
        with self.assertRaises(ToolInputError):
            t1.lambda_handler({})
        r = t1.lambda_handler({"action": "check_correspondent_table",
                               "parameters": {"creditor_agent_bic": "SYNTINBB"}})
        self.assertEqual(r["resolution"], "RESOLVED")


class TestValidateRouting(Base):
    def test_valid(self):
        r = t2.lambda_handler({"debtor_agt": "SYNTGB2L", "creditor_agt": "SYNTINBB", "amount": "2500.50"})
        self.assertTrue(r["valid"])

    def test_failures(self):
        cases = [
            ({"debtor_agt": "SYNTGB2L", "creditor_agt": "SYNTGB2L", "amount": 10}, "same institution"),
            ({"debtor_agt": "SYNTGB2L", "creditor_agt": "SYNTINBB", "amount": 0}, "greater than zero"),
            ({"debtor_agt": "SYNTGB2L", "creditor_agt": "SYNTINBB", "amount": 99999999}, "limit"),
            ({"debtor_agt": "SYNTGB2L", "creditor_agt": "SYNTAEAD", "amount": 10}, "inactive"),
            ({"debtor_agt": "SYNTGB2L", "creditor_agt": "NOPEUS33", "amount": 10}, "not registered"),
            ({"debtor_agt": "bad", "creditor_agt": "SYNTINBB", "amount": 10}, "debtor_agt"),
            # intermediary equals debtor institution
            ({"debtor_agt": "SYNTUS33", "creditor_agt": "SYNTINBB", "amount": 10}, "duplicates"),
        ]
        for event, expected in cases:
            r = t2.lambda_handler(event)
            self.assertFalse(r["valid"], event)
            self.assertTrue(any(expected in n for n in r["notes"]), (event, r["notes"]))

    def test_bad_amount_raises(self):
        for bad in ("abc", True, "NaN", "Infinity"):
            with self.assertRaises(ToolInputError):
                t2.lambda_handler({"debtor_agt": "SYNTGB2L", "creditor_agt": "SYNTINBB", "amount": bad})


class TestCorrectPayload(unittest.TestCase):
    BIC = "CdtTrfTxInf.CdtrAgt.FinInstnId.BICFI"
    IBAN = "CdtTrfTxInf.CdtrAcct.Id.IBAN"

    def test_bic_patch_without_payload(self):
        r = t3.lambda_handler({"field_name": self.BIC, "proposed_value": " syntinbb "})
        self.assertEqual(r["updated_payload"]["CdtTrfTxInf"]["CdtrAgt"]["FinInstnId"]["BICFI"], "SYNTINBB")

    def test_does_not_mutate_input_and_preserves_other_fields(self):
        payload = {"CdtTrfTxInf": {"PmtId": {"EndToEndId": "E2E-1"}, "CdtrAgt": {"FinInstnId": {"BICFI": "OLD"}}}}
        before = repr(payload)
        r = t3.lambda_handler({"field_name": self.BIC, "proposed_value": "SYNTINBB", "payload": payload})
        self.assertEqual(repr(payload), before)
        self.assertEqual(r["updated_payload"]["CdtTrfTxInf"]["PmtId"]["EndToEndId"], "E2E-1")

    def test_iban_checksum(self):
        ok = t3.lambda_handler({"field_name": self.IBAN, "proposed_value": "gb82 west 1234 5698 7654 32"})
        self.assertEqual(ok["updated_payload"]["CdtTrfTxInf"]["CdtrAcct"]["Id"]["IBAN"], "GB82WEST12345698765432")
        with self.assertRaises(ToolInputError):
            t3.lambda_handler({"field_name": self.IBAN, "proposed_value": "GB82WEST12345698765433"})

    def test_policy_blocks(self):
        for field in ("CdtTrfTxInf.IntrBkSttlmAmt.Value", "CdtTrfTxInf.Dbtr.Nm", "RmtInf.Ustrd", 5):
            with self.assertRaises(ToolInputError):
                t3.lambda_handler({"field_name": field, "proposed_value": "1"})
        with self.assertRaises(ToolInputError):
            t3.lambda_handler({"field_name": "CdtTrfTxInf.IntrBkSttlmAmt.Ccy", "proposed_value": "XXX"})


class TestReroute(Base):
    def test_reroute_then_idempotent_retry(self):
        ev = {"payment_id": "PAY-0001", "intermediary_agent": "SYNTUS33"}
        r1 = t4.lambda_handler(ev)
        self.assertEqual(r1["status"], "REROUTED")
        r2 = t4.lambda_handler(ev)
        self.assertEqual(r2["status"], "ALREADY_REROUTED")
        self.assertEqual(r1["new_route"]["route_id"], r2["new_route"]["route_id"])

    def test_conflicting_reroute_rejected(self):
        t4.lambda_handler({"payment_id": "PAY-0002", "intermediary_agent": "SYNTUS33"})
        r = t4.lambda_handler({"payment_id": "PAY-0002", "intermediary_agent": "SYNTGB2L"})
        self.assertEqual(r["status"], "REJECTED")

    def test_rejections_and_bad_input(self):
        self.assertEqual(t4.lambda_handler({"payment_id": "P1", "intermediary_agent": "SYNTAEAD"})["status"], "REJECTED")
        # intermediaries need not have their own row -> accepted
        self.assertEqual(t4.lambda_handler({"payment_id": "P3", "intermediary_agent": "NOPEUS33"})["status"], "REROUTED")
        self.assertEqual(t4.lambda_handler({"payment_id": "P1", "intermediary_agent": "zz"})["status"], "REJECTED")
        with self.assertRaises(ToolInputError):
            t4.lambda_handler({"payment_id": "bad id!", "intermediary_agent": "SYNTUS33"})


if __name__ == "__main__":
    unittest.main()
