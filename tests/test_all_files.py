"""Supporting files: recognised by columns, linked to the ledger, used in the P&L and compared with each other."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from vcfo.accrual import build_pnl
from vcfo.analytics import is_seasonal, same_period_last_year
from vcfo.agents.forecasting import FinancialForecastingAgent
from vcfo.agents.strategy import FinancialStrategyAgent
from vcfo.config import Config
from vcfo.crosscheck import findings
from vcfo.subledgers import detect, label_linked, label_suggestions, link_ledger, load_subledgers, name_score
from vcfo.utils import payer_name


def doc_frame(rows):
    f = pd.DataFrame(rows, columns=["doc_id", "party", "amount", "net", "doc_date", "due_date"])
    for c in ("doc_date", "due_date"):
        f[c] = pd.to_datetime(f[c])
    return f


NO_CREDITS = pd.DataFrame({"target": pd.Series(dtype=str), "party": pd.Series(dtype=str),
                           "amount": pd.Series(dtype=float), "net": pd.Series(dtype=float),
                           "doc_date": pd.Series(dtype="datetime64[ns]")})
INV = {"file": "x1.csv", "kind": "receivable", "has_net": True, "credits": NO_CREDITS, "frame": doc_frame([
    ["S/001", "Blue Lantern Retail Pvt Ltd", 1120.0, 1000.0, "2025-01-05", "2025-02-05"],
    ["S/002", "Blue Lantern Retail Pvt Ltd", 2240.0, 2000.0, "2025-01-20", "2025-02-20"],
    ["S/003", "Corner Shop", 560.0, 500.0, "2025-02-02", "2025-03-02"],
    ["S/004", "Corner Shop", 336.0, 300.0, "2025-02-03", "2025-03-03"]])}


def ledger(rows):
    df = pd.DataFrame(rows, columns=["date_raw", "description", "amount"])
    df["reference_id"], df["counterparty"] = "", ""
    return df


class DetectTest(unittest.TestCase):
    def test_kinds_come_from_columns(self):
        cases = {"settlements": ["settlement_id", "week_start", "week_end", "gross_sales", "commission", "net_payout",
                                 "payout_date"],
                 "orders": ["order_no", "order_date", "order_value", "status"],
                 "employees": ["emp_id", "role", "monthly_ctc", "exit_date"],
                 "loan": ["due_date", "emi", "interest", "principal"],
                 "stock": ["month", "closing_stock_at_cost"]}
        for kind, cols in cases.items():
            self.assertEqual(detect(cols)[0], kind, cols)

    def test_invoices_ledgers_and_summaries_are_left_alone(self):
        for cols in (["invoice_no", "customer", "invoice_date", "due_date", "amount", "status"],
                     ["order_no", "order_date", "due_date", "amount", "status"],
                     ["date", "description", "amount", "category"],
                     ["month", "net_sales", "cogs", "gross_profit", "opex", "stock"]):
            self.assertIsNone(detect(cols), cols)


class LinkTest(unittest.TestCase):
    def link(self, rows):
        return link_ledger(ledger(rows), [INV], {})

    def test_id_in_narration(self):
        out = self.link([["2025-02-01", "NEFT CR/998/BLUE LANTERN RTL/S/001", 1120.0]])
        self.assertEqual((out.reference_id[0], out.link_method[0]), ("S/001", "id"))
        self.assertEqual(out.counterparty[0], "Blue Lantern Retail Pvt Ltd")

    def test_id_must_be_a_whole_word(self):
        self.assertEqual(self.link([["2025-02-01", "NEFT CR/998/OTHER/S/0011", 999.0]]).linked_file[0], "")

    def test_amount_needs_the_party_and_alias_is_learned_from_id_links(self):
        out = self.link([["2025-02-01", "NEFT CR/998/BLANTERN RTL/S/001", 1120.0],
                         ["2025-02-10", "NEFT CR/999/BLANTERN RTL", 2240.0],
                         ["2025-03-01", "NEFT CR/997/SOMEBODY ELSE", 560.0]])
        self.assertEqual(list(out.reference_id), ["S/001", "S/002", ""])
        self.assertEqual(out.link_method[1], "amount and party")

    def test_bounced_cheque_and_its_repayment_settle_the_same_document(self):
        out = self.link([["2025-02-01", "NEFT CR/1/CORNER SHOP/S/004", 336.0], ["2025-03-01", "CHQ DEP 80 CORNER SHOP", 560.0],
                         ["2025-03-03", "CHQ RTN UNPAID CORNER SHOP", -560.0], ["2025-03-20", "CHQ DEP 81 CORNER SHOP", 560.0]])
        self.assertEqual(list(out.reference_id[1:]), ["S/003"] * 3)
        self.assertEqual(out.link_method[2], "reversal")

    def test_name_score(self):
        self.assertGreaterEqual(name_score("Corner Shop", "NEFT/CORNER SHOP LTD"), 0.75)
        self.assertLess(name_score("Corner Shop", "NEFT/HARBOUR FOODS"), 0.75)

    def test_payment_rail_is_not_part_of_the_payee(self):
        self.assertEqual(payer_name("IMPS DR OM TRADERS 123", ""), "OM TRADERS")


def tx_frame(rows):
    cols = ["date", "description", "amount", "category", "std_category", "flow", "classified_by", "reference_id",
            "linked_file"]
    t = pd.DataFrame(rows, columns=cols)
    t["date"] = pd.to_datetime(t["date"])
    t["month"] = t["date"].dt.to_period("M")
    t["counterparty"], t["source"], t["source_row"] = "", "bank.csv", range(2, len(t) + 2)
    return t


class LabelTest(unittest.TestCase):
    def test_linked_rows_take_the_label_and_others_are_only_suggested(self):
        t = tx_frame([["2025-01-01", "A S/001", 10.0, "Receipt", "Revenue", "operating_revenue", "label", "S/001", "x1.csv"],
                      ["2025-01-02", "B", 11.0, "Unlabelled", "Other", "other_income", "direction-fallback", "S/002", "x1.csv"],
                      ["2025-01-03", "GST CHALLAN 11", -5.0, "GST", "Taxes", "operating_expense", "label", "", ""],
                      ["2025-01-04", "GST CHALLAN 12", -6.0, "Unlabelled", "Other", "operating_expense",
                       "direction-fallback", "", ""]])
        self.assertEqual(label_linked(t), 1)
        self.assertEqual((t.category[1], t.classified_by[1]), ("Receipt", "linked document"))
        s = label_suggestions(t)
        self.assertEqual([x["suggested_category"] for x in s], ["GST"])
        self.assertEqual(t.category[3], "Unlabelled")          # never applied


class PnlTest(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(sales_tax_rate=None, opening_stock=900.0, currency_symbol="", approval_limit=50000)
        self.bills = {"file": "x2.csv", "kind": "payable", "has_net": True, "credits": NO_CREDITS, "frame": doc_frame([
            ["B-01", "Mill", 1120.0, 1000.0, "2025-01-10", "2025-02-10"], ["B-02", "Mill", 560.0, 500.0, "2025-02-10", "2025-03-10"]])}
        self.dir = tempfile.TemporaryDirectory()
        Path(self.dir.name, "q.csv").write_text("month,closing_stock\n2025-01,700\n2025-02,800\n", encoding="utf-8")
        self.subs = load_subledgers(Path(self.dir.name), set())
        self.tx = tx_frame([
            ["2025-02-01", "S/001", 1120.0, "Receipt", "Revenue", "operating_revenue", "label", "S/001", "x1.csv"],
            ["2025-02-11", "B-01", -1120.0, "Purchases", "Cost of Revenue", "operating_expense", "label", "B-01", "x2.csv"],
            ["2025-02-12", "RENT", -200.0, "Rent", "Rent", "operating_expense", "label", "", ""],
            ["2025-02-20", "GST CHALLAN", -120.0, "GST Payment", "Taxes", "operating_expense", "label", "", ""]])

    def tearDown(self):
        self.dir.cleanup()

    def test_tax_exclusive_profit_with_cost_of_goods_from_stock(self):
        p = build_pnl([INV, self.bills], self.subs, self.tx, ("2025-01-01", "2025-02-28"), self.cfg)
        self.assertEqual([m["revenue"] for m in p["monthly"]], [3000.0, 800.0])
        self.assertEqual([m["cogs"] for m in p["cost_of_goods"]["monthly"]], [1200.0, 400.0])   # 900+1000-700; 700+500-800
        self.assertEqual([m["expenses"] for m in p["monthly"]], [1200.0, 600.0])     # rent in; GST and bill payment out
        self.assertEqual(p["sales_tax_paid_excluded"], 120.0)

    def test_not_built_without_extra_files(self):
        plain = {**INV, "has_net": False}
        self.assertIsNone(build_pnl([plain], {}, self.tx, ("2025-01-01", "2025-02-28"), self.cfg))


class FindingsTest(unittest.TestCase):
    cfg = SimpleNamespace(currency_symbol="", approval_limit=50000)

    def run_checks(self, rows, subs=None, documents=None):
        return {x["kind"]: x for x in findings(documents or {}, subs or {}, tx_frame(rows), ("2025-01-01", "2025-12-31"),
                                               self.cfg)}

    def test_split_payments(self):
        row = lambda d, a: [d, "IMPS DR NEW TRADER", a, "Packing", "Other", "operating_expense", "label", "", ""]
        hit = self.run_checks([row("2025-03-01", -49500.0), row("2025-03-02", -48800.0), row("2025-03-03", -49200.0)])
        self.assertEqual(hit["split_payments"]["amount"], 147500.0)
        self.assertNotIn("split_payments", self.run_checks([row("2025-03-01", -49500.0), row("2025-05-02", -48800.0),
                                                            row("2025-08-03", -49200.0)]))

    def test_short_settlement(self):
        sub = {"settlements": {"file": "m.csv", "frame": pd.DataFrame({
            "id": ["ST-1", "ST-2", "ST-3"], "net": [100.0, 200.0, 300.0],
            "date": pd.to_datetime(["2025-02-01", "2025-03-01", "2026-02-01"])})}}
        row = lambda i, a: ["2025-03-02", i, a, "Payout", "Revenue", "operating_revenue", "label", i, "m.csv"]
        hit = self.run_checks([row("ST-1", 100.0), row("ST-2", 120.0)], sub)["short_settlements"]
        self.assertEqual((hit["amount"], len(hit["items"])), (80.0, 1))       # ST-3 is not due yet

    def test_pay_after_exit_allows_the_last_month_in_arrears(self):
        sub = {"employees": {"file": "e.csv", "frame": pd.DataFrame({
            "id": ["E-01"], "pay": [1000.0], "exit": pd.to_datetime(["2025-03-31"])})}}
        row = lambda d: [d, "SAL E-01", -1000.0, "Salary", "Payroll", "operating_expense", "label", "E-01", "e.csv"]
        self.assertNotIn("paid_after_exit", self.run_checks([row("2025-04-07")], sub))
        self.assertEqual(self.run_checks([row("2025-04-07"), row("2025-05-07")], sub)["paid_after_exit"]["amount"], 1000.0)


class CashFloorTest(unittest.TestCase):
    def test_overdraft_moves_the_cash_out_point(self):
        import numpy as np
        flat = {"forecast": np.zeros(3), "sigma": 0.0}
        mc = lambda floor: FinancialForecastingAgent._monte_carlo(flat, flat, -10.0, 3, 5, 1, np.full(3, 10.0), floor)
        self.assertEqual(list(mc(0.0)["prob_negative_by_month"]), [1.0, 1.0, 1.0])
        self.assertEqual(list(mc(-25.0)["prob_negative_by_month"]), [0.0, 1.0, 1.0])

    def test_nested_profile_settings(self):
        import json
        profile = {"company_name": "Acme", "currency": "INR", "data_period": {"start": "2025-01-01", "end": "2025-12-31"},
                   "opening_cash": 10, "banking": {"sanctioned_od_limit": 500}, "tax": {"gst_rate_on_sales": 0.12},
                   "controls": {"single_payment_approval_limit": 50}}
        with tempfile.TemporaryDirectory() as d:
            Path(d, "company_profile.json").write_text(json.dumps(profile), encoding="utf-8")
            cfg = Config.load(input_dir=Path(d), output_dir=Path(d))
        self.assertEqual((cfg.credit_limit, cfg.sales_tax_rate, cfg.approval_limit), (500.0, 0.12, 50.0))

    def test_seasonal_rise_is_not_accelerating_spend(self):
        months = [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 7)]
        v = dict(zip(months, [1] * 3 + [2] * 3 + [1] * 9 + [2] * 3))
        self.assertTrue(is_seasonal(1.0, same_period_last_year(pd.Series(v))))
        flat = {**v, "2025-04": 1, "2025-05": 1, "2025-06": 1}
        self.assertFalse(is_seasonal(1.0, same_period_last_year(pd.Series(flat))))


if __name__ == "__main__":
    unittest.main()
