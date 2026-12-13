"""Receivables and accrual revenue from invoices, reporting basis, data-quality evidence, volatility,
benchmark-capped recommendations, channels vs customers and duplicates net of refunds.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from vcfo.agents.cash_flow import CashFlowAnalystAgent  # noqa: E402
from vcfo.config import Config  # noqa: E402
from vcfo.orchestrator import run_pipeline  # noqa: E402
from vcfo.utils import get_number_format, set_number_format  # noqa: E402

MONTHS = range(1, 7)            # Jan-Jun 2025


def _run(inp: Path, out: Path, **profile):
    prof = {"company_name": "Example Co", "currency": "INR", "opening_cash": 2000000,
            "data_period": {"start": "2025-01-01", "end": "2025-06-30"}, **profile}
    (inp / "company_profile.json").write_text(json.dumps(prof), encoding="utf-8")
    logging.getLogger("vcfo").disabled = True
    try:
        return run_pipeline(Config.load(inp, out))
    finally:
        logging.getLogger("vcfo").disabled = False


def write_invoice_company(inp: Path) -> None:
    """Alpha pays every invoice 20 days after issue; Beta stopped paying after February; an online store
    collects 20 small orders a month with no invoice; December 2024 invoices are paid in January."""
    inv = ["invoice_id,customer,invoice_type,invoice_date,due_date,amount,payment_status,payment_date"]
    led = ["date,txn_id,description,counterparty,category,sub_category,type,amount,payment_method,reference_id"]
    n = 0

    def ledger(d: date, desc, cp, cat, sub, typ, amt, method="NEFT", ref=""):
        nonlocal n
        n += 1
        led.append(f"{d.isoformat()},T{n:04d},{desc},{cp},{cat},{sub},{typ},{amt},{method},{ref}")

    def invoice(iid, cust, typ, issued: date, amount, paid: date | None):
        due = issued + timedelta(days=30)
        inv.append(f"{iid},{cust},{typ},{issued},{due},{amount},{'Paid' if paid else 'Overdue'},{paid or ''}")
        if paid:
            ledger(paid, f"Payment received {iid}", cust, "Subscription Revenue", "Customer collection",
                   "income", amount, ref=iid)

    invoice("INV-A-00", "Alpha Ltd", "Subscription", date(2024, 12, 15), 100000, date(2025, 1, 5))
    invoice("INV-B-00", "Beta Ltd", "Subscription", date(2024, 12, 15), 50000, date(2025, 1, 5))
    for m in MONTHS:
        first = date(2025, m, 1)
        invoice(f"INV-A-{m:02d}", "Alpha Ltd", "Subscription", first, 100000, first + timedelta(days=20))
        invoice(f"INV-B-{m:02d}", "Beta Ltd", "Subscription", first, 50000,
                first + timedelta(days=20) if m <= 2 else None)
        for k in range(20):
            ledger(date(2025, m, 3 + k), f"Online order ORD{m:02d}{k:02d}", "WebShop online orders",
                   "Self-serve Sales", "Online subscription", "income", 1000, "Gateway", f"ORD{m:02d}{k:02d}")
        ledger(date(2025, m, 25), "Salaries", "Staff", "Salaries", "Monthly salary", "expense", 160000)
        ledger(date(2025, m, 5), "Office rent", "Landlord LLP", "Rent", "Office rent", "expense", 20000)
        ledger(date(2025, m, 7), "Cloud hosting", "CloudCo", "Software", "Cloud hosting", "expense", 10000)
    ledger(date(2025, 2, 7), "Cloud hosting", "CloudCo", "Software", "Cloud hosting", "expense", 10000)  # duplicate
    ledger(date(2025, 3, 18), "Refund of duplicate payment", "CloudCo", "Vendor Refund",
           "Duplicate payment reversal", "income", 10000)                                            # ... refunded
    ledger(date(2025, 4, 5), "Office rent", "Landlord LLP", "Rent", "Office rent", "expense", 20000)  # duplicate
    ledger(date(2025, 4, 10), "Laptops", "IT Store", "Other", "Equipment (capex)", "expense", 30000)
    (inp / "invoices.csv").write_text("\n".join(inv) + "\n", encoding="utf-8")
    (inp / "transactions.csv").write_text("\n".join(led) + "\n", encoding="utf-8")


class ReceivablesPipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._fmt = get_number_format()
        cls._tmp = tempfile.TemporaryDirectory()
        inp = Path(cls._tmp.name) / "input"
        inp.mkdir()
        write_invoice_company(inp)
        cls.out = Path(cls._tmp.name) / "output"
        cls.ctx = _run(inp, cls.out)
        cls.fs = cls.ctx.results["financial_summary"]
        cls.rc = cls.fs["receivables"]
        cls.st = cls.ctx.results["strategy"]
        cls.report = (cls.out / "reports" / "cfo_report.md").read_text(encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        set_number_format(cls._fmt)
        cls._tmp.cleanup()

    def test_invoices_are_not_added_to_the_money_table(self) -> None:
        self.assertIn("invoices.csv", self.ctx.validation.files_excluded)
        self.assertEqual(self.fs["totals"]["cash"]["revenue"], 850000 + 120000)

    def test_accrual_revenue_reconciles_to_cash_through_receivables(self) -> None:
        av = self.rc["accrual_vs_cash"]
        self.assertEqual(av["documented_accrual"], 900000)            # 6 x (100,000 + 50,000) issued in period
        self.assertEqual(av["undocumented_same_both_bases"], 120000)  # online orders, no invoice
        self.assertEqual(av["opening_outstanding"], 150000)           # December invoices paid in January
        self.assertEqual(av["closing_outstanding"], 200000)           # Beta, March to June
        self.assertEqual(av["accrual_total"] - av["change_in_outstanding"], av["cash_total"])
        self.assertTrue(av["reconciles"])
        t = self.fs["totals"]
        self.assertEqual((t["basis"], t["revenue"]), ("accrual", 1020000))
        self.assertEqual(t["basis_label"], "accrual revenue, cash-basis expenses (no payables data)")
        self.assertEqual(t["cash"]["revenue"], 970000)
        self.assertIn("(accrual", self.report)
        self.assertIn("(cash,", self.report)
        self.assertIn("increase in receivables", self.report)

    def test_ageing_overdue_customers_collection_and_stopped_paying(self) -> None:
        ageing = {a["bucket"]: a["amount"] for a in self.rc["ageing"]}
        self.assertEqual(ageing, {"Not yet due": 50000, "0-30": 50000, "31-60": 50000, "61-90": 0, "90+": 50000})
        self.assertEqual(self.rc["overdue_total"], 150000)
        self.assertEqual(self.rc["top_overdue"][0]["party"], "Beta Ltd")
        self.assertEqual(self.rc["top_overdue"][0]["last_payment"], "2025-02-21")
        self.assertEqual([r["party"] for r in self.rc["stopped_paying"]], ["Beta Ltd"])
        self.assertEqual(self.rc["collection"]["documents_paid_in_period"], 10)
        # 8 invoices paid in 20 days, the two December ones in 21 days
        self.assertAlmostEqual(self.rc["collection"]["average_days_to_collect"], (8 * 20 + 2 * 21) / 10, places=1)

    def test_overdue_above_threshold_raises_a_receivables_risk(self) -> None:
        self.assertAlmostEqual(self.rc["overdue_share_of_monthly_revenue"], round(150000 / 170000, 4), places=4)
        self.assertEqual(self.rc["risk"]["severity"], "high")          # 88% > 2 x 25%
        self.assertIn("Overdue receivables", [r["risk"] for r in self.st["risks"]])
        self.assertIn("## Receivables", self.report)
        self.assertIn("Customers who have stopped paying", self.report)

    def test_channels_are_not_customers(self) -> None:
        cu = self.fs["customers"]
        self.assertEqual([c["name"] for c in cu["channels"]], ["WebShop online orders"])
        self.assertNotIn("WebShop online orders", [c["name"] for c in cu["top"]])
        self.assertEqual(cu["top_customer"]["name"], "Alpha Ltd")

    def test_duplicates_are_net_of_later_refunds(self) -> None:
        dups = {a["description"]: a for a in self.fs["anomalies"] if a.get("duplicate")}
        self.assertEqual(set(dups), {"Cloud hosting", "Office rent"})
        self.assertIsNotNone(dups["Cloud hosting"]["duplicate"]["refunded"])
        self.assertEqual(dups["Cloud hosting"]["severity"], "low")
        self.assertIsNone(dups["Office rent"]["duplicate"]["refunded"])
        self.assertEqual(dups["Office rent"]["severity"], "high")
        rec = next(o for o in self.st["cost_opportunities"] if o["title"].startswith("Recover"))
        self.assertEqual(rec["one_off_recovery"], 20000)                 # the refunded 10,000 is not counted

    def test_top_ten_unusual_transactions_carry_amount_reason_and_severity(self) -> None:
        self.assertIn("Top 10 unusual transactions", self.report)
        for a in self.fs["anomalies"]:
            self.assertIn(a["severity"], ("high", "medium", "low"))
            self.assertTrue(a["reason"])
        order = {"high": 0, "medium": 1, "low": 2}
        sev = [order[a["severity"]] for a in self.fs["anomalies"]]
        self.assertEqual(sev, sorted(sev))

    def test_benchmark_based_recommendations_are_capped_and_labelled(self) -> None:
        bench = [r for r in self.st["recommendations"] if r["benchmark_based"]]
        self.assertTrue(bench)                                  # payroll is 94% of revenue vs a 60% benchmark
        for r in bench:
            self.assertIn(r["priority"], ("medium", "low"))
            self.assertIn("(benchmark-based)", r["title"])
        payroll = next(r for r in bench if r["title"].startswith("Hold new hires"))
        self.assertEqual(payroll.get("priority_before_cap"), "high")

    def test_cash_reporting_basis_from_the_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "input"
            inp.mkdir()
            write_invoice_company(inp)
            ctx = _run(inp, Path(tmp) / "output", reporting_basis="cash")
        t = ctx.results["financial_summary"]["totals"]
        self.assertEqual((t["basis"], t["revenue"]), ("cash", 970000))
        self.assertIsNotNone(ctx.results["financial_summary"]["receivables"])   # still analysed


class DataQualityEvidenceTest(unittest.TestCase):
    """A summary file that disagrees with the ledger in two cells lowers the score and is listed."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._fmt = get_number_format()
        cls._tmp = tempfile.TemporaryDirectory()
        inp = Path(cls._tmp.name) / "input"
        inp.mkdir()
        costs = {"Salaries": 300000, "Rent": 80000, "Software": 25000, "Marketing": 40000}
        led = ["date,txn_id,description,category,sub_category,type,amount"]
        summ = ["month,salaries,rent,software,marketing,total_expenses"]
        n = 0
        for m in MONTHS:
            n += 1
            led.append(f"2025-{m:02d}-02,T{n:03d},x,Subscription Revenue,Customer collection,income,500000")
            for cat, amt in costs.items():
                n += 1
                led.append(f"2025-{m:02d}-1{len(cat) % 9},T{n:03d},x,{cat},{cat},expense,{amt + 1000 * m}")
            vals = [costs[c] + 1000 * m for c in costs]
            if m == 3:                       # breakdown differs from the ledger; the total still agrees
                vals[0] += 5000
                vals[1] -= 5000
            summ.append(f"2025-{m:02d}," + ",".join(str(v) for v in vals) + f",{sum(vals)}")
        (inp / "ledger.csv").write_text("\n".join(led) + "\n", encoding="utf-8")
        (inp / "expense_summary.csv").write_text("\n".join(summ) + "\n", encoding="utf-8")
        cls.ctx = _run(inp, Path(cls._tmp.name) / "output", opening_cash=1000000)
        cls.dq = cls.ctx.validation.data_quality

    @classmethod
    def tearDownClass(cls) -> None:
        set_number_format(cls._fmt)
        cls._tmp.cleanup()

    def test_score_comes_from_reproduced_figures_and_component_differences(self) -> None:
        self.assertIn("expense_summary.csv", self.ctx.validation.files_excluded)   # not double counted
        c = self.dq["components"]
        self.assertEqual((c["summary_figures_checked"], c["summary_figures_reproduced"]), (30, 28))
        self.assertEqual(c["component_differences"], 1)
        self.assertEqual(c["unclassified_share_of_money"], 0)
        self.assertEqual(self.dq["score"], round(100 - 50 * (2 / 30) - 2 * 1))
        self.assertEqual(self.ctx.validation.data_quality_score, self.dq["score"])

    def test_figures_that_could_not_be_reproduced_are_listed(self) -> None:
        bad = {(u["column"], u["period"], u["summary_value"], u["ledger_value"])
               for u in self.dq["reconciliation"]["unreproduced"]}
        self.assertEqual(bad, {("salaries", "2025-03", 308000.0, 303000.0), ("rent", "2025-03", 78000.0, 83000.0)})
        report = (Path(self._tmp.name) / "output" / "validation" / "data_validation_report.md").read_text("utf-8")
        self.assertIn("Figures that could not be reproduced", report)


class VolatilityTest(unittest.TestCase):
    cfg = SimpleNamespace(volatility_min_mean_to_std=1.0, volatility_std_share_of_opex=0.25)
    full = pd.period_range("2025-01", "2025-06", freq="M")

    def test_cv_is_skipped_when_the_mean_is_small_relative_to_the_std(self) -> None:
        op_cf = pd.Series([50000, -60000, 40000, -45000, 30000, -20000], index=self.full, dtype=float)
        opex = pd.Series(500000.0, index=self.full)
        v = CashFlowAnalystAgent._volatility(op_cf, opex, self.full, self.cfg)
        self.assertEqual(v["method"], "std_share_of_opex")
        self.assertIsNone(v["cv"])
        self.assertAlmostEqual(v["std_share_of_opex"], round(op_cf.std() / 500000, 4), places=4)
        self.assertFalse(v["volatile"])                                  # about 9% of opex

    def test_cv_is_used_when_the_mean_is_clearly_away_from_zero(self) -> None:
        op_cf = pd.Series([100000, 120000, 90000, 110000, 95000, 105000], index=self.full, dtype=float)
        v = CashFlowAnalystAgent._volatility(op_cf, pd.Series(400000.0, index=self.full), self.full, self.cfg)
        self.assertEqual(v["method"], "coefficient_of_variation")
        self.assertAlmostEqual(v["cv"], round(op_cf.std() / op_cf.mean(), 3), places=3)


if __name__ == "__main__":
    unittest.main()
