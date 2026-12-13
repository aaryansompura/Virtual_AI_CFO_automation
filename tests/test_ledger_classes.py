"""Every ledger entry gets one class; refunds, deposits, capex and interest stay out of operating profit;
the cash flow statement separates operating / investing / financing; burn and runway are reported twice.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from vcfo.classification import (FINANCING, INVESTING, LEDGER_CLASSES, OPERATING_REVENUE, OPEX,  # noqa: E402
                                 OTHER_INCOME, Rules, classify, flag_one_offs)
from vcfo.config import Config  # noqa: E402
from vcfo.orchestrator import run_pipeline  # noqa: E402
from vcfo.utils import get_number_format, set_number_format  # noqa: E402

REVENUE_PER_MONTH = 380000
RECURRING_COSTS = {("Salaries", "Monthly salary"): 300000, ("Rent", "Office rent"): 80000,
                   ("Software", "Cloud hosting"): 20000}
# (month, category, sub-category, type, amount, expected class)
SPECIAL = [
    (1, "Rent", "Security deposit", "expense", 240000, INVESTING),
    (2, "Other", "Equipment (capex)", "expense", 150000, INVESTING),
    (2, "Vendor Refund", "Duplicate payment reversal", "income", 12000, OTHER_INCOME),
    (3, "Equity Funding", "Seed round", "income", 2000000, FINANCING),
    (3, "Interest Income", "Bank interest", "income", 3000, OTHER_INCOME),
    (4, "Other", "Office fit-out (capex)", "expense", 90000, INVESTING),
    (4, "Other Income", "Provision write-back", "income", 7000, OTHER_INCOME),
    (5, "Security Deposit Refund", "Deposit refund", "income", 100000, INVESTING),
    (6, "Interest Income", "Bank interest", "income", 3000, OTHER_INCOME),
    (6, "Loans", "Loan interest", "expense", 5000, FINANCING),
    (6, "Marketing", "Events", "expense", 50000, OPEX),          # operating, but a one-off
]


def ledger_rows() -> list[tuple]:
    rows = []
    for m in range(1, 7):
        rows.append((m, "Subscription Revenue", "Customer collection", "income", REVENUE_PER_MONTH))
        rows += [(m, c, sc, "expense", amt) for (c, sc), amt in RECURRING_COSTS.items()]
    rows += [r[:5] for r in SPECIAL]
    return rows


class ClassOfEachEntryTest(unittest.TestCase):
    def test_each_label_gets_the_expected_single_class(self) -> None:
        for _, cat, sub, typ, _, expected in SPECIAL:
            with self.subTest(category=cat, sub_category=sub):
                cls = classify(cat, 1 if typ == "income" else -1, "", sub)[2]
                self.assertEqual(cls, expected)
                self.assertIn(cls, LEDGER_CLASSES)
        self.assertEqual(classify("Subscription Revenue", 1, "", "Customer collection")[2], OPERATING_REVENUE)
        self.assertEqual(classify("Implementation Services", 1, "", "Customer collection")[2], OPERATING_REVENUE)
        for label in ("Interest Income", "Vendor Refund", "Tax refund", "Bad debt write-back"):
            self.assertEqual(classify(label, 1)[2], OTHER_INCOME, label)
        for label in ("Security deposit", "Laptops", "Furniture", "Leasehold improvements", "Capex"):
            self.assertEqual(classify(label, -1)[2], INVESTING, label)
        for label in ("Pre-Series A", "Loan repayment", "Interest paid", "Share issue costs"):
            self.assertEqual(classify(label, -1 if "Series" not in label else 1)[2], FINANCING, label)


class OperatingProfitPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        inp = Path(cls._tmp.name) / "input"
        cls.out = Path(cls._tmp.name) / "output"
        inp.mkdir()
        lines = ["date,txn_id,description,category,sub_category,type,amount"]
        for i, (m, cat, sub, typ, amt) in enumerate(ledger_rows(), 1):
            # descriptions deliberately mislead; they must not matter
            lines.append(f"2025-{m:02d}-{(i % 25) + 2:02d},T{i:04d},Sales revenue expense item {i},{cat},{sub},{typ},{amt}")
        (inp / "ledger.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (inp / "company_profile.json").write_text(json.dumps({
            "company_name": "Example Co", "currency": "INR", "opening_cash": 1500000,
            "data_period": {"start": "2025-01-01", "end": "2025-06-30"}}), encoding="utf-8")
        cls._fmt = get_number_format()
        logging.getLogger("vcfo").disabled = True
        try:
            cls.ctx = run_pipeline(Config.load(inp, cls.out))
        finally:
            logging.getLogger("vcfo").disabled = False
        cls.fs = cls.ctx.results["financial_summary"]
        cls.cf = cls.ctx.results["cash_flow"]

    @classmethod
    def tearDownClass(cls) -> None:
        set_number_format(cls._fmt)
        cls._tmp.cleanup()

    def test_every_entry_has_exactly_one_ledger_class(self) -> None:
        self.assertTrue(self.ctx.transactions["flow"].isin(LEDGER_CLASSES).all())
        self.assertEqual(len(self.ctx.transactions), len(ledger_rows()))

    def test_refunds_deposits_capex_and_interest_are_not_in_operating_profit(self) -> None:
        t = self.fs["totals"]
        op_revenue = 6 * REVENUE_PER_MONTH
        op_expense = 6 * sum(RECURRING_COSTS.values()) + 50000
        self.assertEqual(t["revenue"], op_revenue)
        self.assertEqual(t["expenses"], op_expense)
        self.assertEqual(t["operating_profit"], op_revenue - op_expense)
        self.assertAlmostEqual(t["operating_margin"], round((op_revenue - op_expense) / op_revenue, 4))
        # other income is a separate line below operating profit
        self.assertEqual(t["other_income"], 3000 + 12000 + 7000 + 3000)
        self.assertEqual(t["profit_after_other_income"], op_revenue - op_expense + 25000)
        # monthly profit and growth use operating figures only
        jan = self.fs["monthly"][0]
        self.assertEqual((jan["revenue"], jan["expenses"]), (REVENUE_PER_MONTH, sum(RECURRING_COSTS.values())))
        self.assertEqual(self.fs["monthly"][1]["revenue_growth"], 0.0)   # the Feb refund is not growth

    def test_cash_flow_statement_separates_the_three_activities(self) -> None:
        st, tot = self.cf["cash_flow_statement"], self.cf["totals"]
        self.assertEqual(st["investing"]["entries"], 4)
        self.assertEqual(st["investing"]["outflows"], 240000 + 150000 + 90000)
        self.assertEqual(st["investing"]["inflows"], 100000)
        self.assertEqual(tot["investing_cf"], -380000)
        self.assertNotEqual(tot["investing_cf"], 0)
        self.assertEqual(tot["financing_cf"], 2000000 - 5000)
        self.assertEqual(tot["operating_cf"], self.fs["totals"]["operating_profit"] + 25000)
        self.assertEqual(tot["operating_cf"] + tot["investing_cf"] + tot["financing_cf"], tot["net_cash_flow"])
        report = (self.out / "analysis" / "cash_flow_analysis.md").read_text(encoding="utf-8")
        for heading in ("Net cash from operating activities", "Net cash from investing activities",
                        "Net cash from financing activities"):
            self.assertIn(heading, report)

    def test_burn_and_runway_reported_including_and_excluding_investing_and_one_offs(self) -> None:
        views = self.cf["burn"]["views"]
        incl, excl = views["including_investing_and_one_offs"], views["excluding_investing_and_one_offs"]
        self.assertEqual(self.cf["burn"]["window_months"], ["2025-04", "2025-05", "2025-06"])
        # gross incl. below minus 380,000 of revenue; the May deposit refund and other income are not netted
        self.assertAlmostEqual(incl["net_burn"], (490000 + 400000 + 450000) / 3 - 380000, places=2)
        # gross incl.: operating spend + investing outflows (Apr fit-out 90,000; Jun events 50,000)
        self.assertAlmostEqual(incl["gross_burn"], (490000 + 400000 + 450000) / 3, places=2)
        # core operating only: Apr / May / Jun each 380,000 - 400,000 = -20,000 (the June events happened
        # once, so they are one-off; interest and the write-back are other income, not operating)
        self.assertAlmostEqual(excl["net_burn"], 20000, places=2)
        self.assertAlmostEqual(excl["gross_burn"], 400000, places=2)
        self.assertAlmostEqual(self.cf["burn"]["core_operating_result_avg"], -20000, places=2)
        cash = self.cf["current_cash"]
        self.assertAlmostEqual(incl["runway_months"], round(cash / (200000 / 3), 2), places=2)
        self.assertAlmostEqual(excl["runway_months"], round(cash / 20000, 2), places=2)
        report = (self.out / "reports" / "cfo_report.md").read_text(encoding="utf-8")
        self.assertIn("Including investing and one-off items", report)
        self.assertIn("Excluding investing and one-off items", report)

    def test_gross_burn_excluding_is_at_most_including_and_strictly_less_with_investing_outflows(self) -> None:
        views = self.cf["burn"]["views"]
        gi = views["including_investing_and_one_offs"]["gross_burn"]
        ge = views["excluding_investing_and_one_offs"]["gross_burn"]
        self.assertLessEqual(ge, gi)
        self.assertGreater(self.cf["burn"]["investing_outflows_in_window"], 0)   # Apr fit-out is in the window
        self.assertLess(ge, gi)
        self.assertAlmostEqual(gi - ge, (90000 + 50000) / 3, places=2)           # investing + one-off events

    def test_gross_burn_views_equal_without_investing_or_one_offs_in_the_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp, out = Path(tmp) / "input", Path(tmp) / "output"
            inp.mkdir()
            lines = ["date,txn_id,description,category,sub_category,type,amount"]
            for m in range(1, 7):
                lines += [f"2025-{m:02d}-05,R{m},x,Subscription Revenue,Customer collection,income,380000",
                          f"2025-{m:02d}-06,S{m},x,Salaries,Monthly salary,expense,300000",
                          f"2025-{m:02d}-07,P{m},x,Rent,Office rent,expense,90000"]
            lines.append("2025-01-20,C1,x,Other,Equipment (capex),expense,150000")   # investing, before window
            (inp / "ledger.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (inp / "company_profile.json").write_text(json.dumps({
                "currency": "INR", "opening_cash": 500000,
                "data_period": {"start": "2025-01-01", "end": "2025-06-30"}}), encoding="utf-8")
            logging.getLogger("vcfo").disabled = True
            try:
                cf = run_pipeline(Config.load(inp, out)).results["cash_flow"]
            finally:
                logging.getLogger("vcfo").disabled = False
        v = cf["burn"]["views"]
        self.assertEqual(cf["burn"]["investing_outflows_in_window"], 0)
        self.assertEqual(v["including_investing_and_one_offs"]["gross_burn"],
                         v["excluding_investing_and_one_offs"]["gross_burn"])

    def test_one_offs_are_rare_operating_items_only(self) -> None:
        tx = self.ctx.transactions
        flagged = set(zip(tx.loc[tx["one_off"], "category"], tx.loc[tx["one_off"], "sub_category"]))
        self.assertEqual(flagged, {("Marketing", "Events"), ("Vendor Refund", "Duplicate payment reversal"),
                                   ("Other Income", "Provision write-back")})


class OneOffTest(unittest.TestCase):
    def frame(self, rows):
        return pd.DataFrame(rows, columns=["category", "sub_category", "flow", "month", "amount"])

    def test_costs_that_recur_yearly_are_not_one_off(self) -> None:
        df = self.frame([
            ("Salaries", "Festival bonus", OPEX, "2024-10", -700000),     # every Diwali
            ("Salaries", "Festival bonus", OPEX, "2025-10", -725000),
            ("Other", "Audit fees", OPEX, "2025-06", -370000),           # yearly
            ("Other", "Audit fees", OPEX, "2026-06", -370000),
            ("Other", "Miscellaneous", OPEX, "2025-11", -475000),        # once
            ("Vendor Refund", "Duplicate payment reversal", OTHER_INCOME, "2025-02", 75000),   # once
            ("Other", "Equipment (capex)", INVESTING, "2025-03", -90000),  # investing: handled separately
        ])
        self.assertEqual(flag_one_offs(df).tolist(), [False, False, False, False, True, True, False])
        forced = flag_one_offs(df, one_off=["Audit fees"], recurring=["Miscellaneous"])
        self.assertEqual(forced.tolist(), [False, False, True, True, False, True, False])


class DatedRuleTest(unittest.TestCase):
    def test_legal_fees_for_a_round_are_financing_only_inside_the_rule_dates(self) -> None:
        rules = Rules(classification_rules=[{"match": "legal fees", "applies_to": "sub_category",
                                             "class": "financing", "category": "Fundraising Costs",
                                             "date_from": "2026-03-01", "date_to": "2026-03-31"}])
        inside = classify("Other", -1, "", "Legal fees", rules, pd.Timestamp("2026-03-24"))
        before = classify("Other", -1, "", "Legal fees", rules, pd.Timestamp("2025-08-10"))
        self.assertEqual(inside[1:3], ("Fundraising Costs", FINANCING))
        self.assertEqual(before[1:3], ("Professional Services", OPEX))
        with self.assertRaisesRegex(ValueError, "date_from is after date_to"):
            Rules(classification_rules=[{"match": "x", "class": "financing", "date_from": "2026-04-01",
                                         "date_to": "2026-03-01"}])


if __name__ == "__main__":
    unittest.main()
