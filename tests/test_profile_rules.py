"""Working calendar, bounced payments, statutory due dates, sales-tax name, working-capital levels and the ranking rule.

write_company() is also a scored dataset (tests/score_datasets.py): its planted facts are in EXPECTED."""
from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from vcfo.agents.strategy import FinancialStrategyAgent  # noqa: E402
from vcfo.config import Config, SettingsError  # noqa: E402
from vcfo.orchestrator import run_pipeline  # noqa: E402
from vcfo.utils import get_number_format, set_number_format  # noqa: E402
from vcfo.workdays import WorkCalendar  # noqa: E402
from vcfo.working_capital import measure  # noqa: E402

START, END = date(2024, 4, 1), date(2025, 11, 30)
MONTHS = [(2024 + (m - 1) // 12, (m - 1) % 12 + 1) for m in range(4, 24)]

EXPECTED = [
    ["bounced payment is a risk", "risk", "(?i)bounced"],
    ["bounced payment names the customer", "text", "(?i)bounced[^\\n]*Delta Mart"],
    ["late GST payment found", "text", "2025-06-27[^\\n]*7 days|7 days[^\\n]*2025-06-27"],
    ["due date on a Sunday moves to Monday", "no_text", "2025-07-21[^\\n]*late"],
    ["due date on a national holiday moves on", "no_text", "2025-08-16[^\\n]*late"],
    ["3rd Saturday is a working day in India", "no_signal", "2025-07-19", "Boiler repair", "weekend"],
    ["festival order seen last year is not unusual", "no_anomaly", "2025-10-25", "Alpha"],
    ["receivable days compared with last year", "text", "(?i)receivable days"],
    ["tax carries the profile's name", "no_text", "(?i)sales tax"],
    ["cash figures labelled incl. GST", "text", "incl\\. GST"],
]


def write_company(inp: Path) -> None:
    """20 months. Alpha's October order is three times the others in both years; Beta paid in 25 days until May 2025 and
    in 85 days since; Gamma's cheque bounced and was replaced, Delta's bounced and was not; GST for June 2025 was paid a
    week late; every other due date on a day off was met on the next working day."""
    inv = ["invoice_id,customer,invoice_type,invoice_date,due_date,amount,payment_status,payment_date"]
    led = ["date,txn_id,description,counterparty,category,sub_category,type,amount,payment_method,reference_id"]
    n = 0

    def ledger(d: date, desc, cp, cat, sub, typ, amt, ref=""):
        nonlocal n
        n += 1
        if START <= d <= END:
            led.append(f"{d.isoformat()},T{n:05d},{desc},{cp},{cat},{sub},{typ},{amt},NEFT,{ref}")

    def invoice(iid, cust, issued: date, amount, pay_after: int):
        paid = issued + timedelta(days=pay_after)
        paid = paid if paid <= END else None
        inv.append(f"{iid},{cust},Goods,{issued},{issued + timedelta(days=30)},{amount},{'Paid' if paid else 'Open'},"
                   f"{paid or ''}")
        if paid:
            ledger(paid, f"Payment received {iid} {cust}", cust, "Product Sales", "Customer collection", "income", amount, iid)

    roll = {date(2024, 10, 20): 21, date(2025, 4, 20): 21, date(2025, 6, 20): 27, date(2025, 7, 20): 21}
    for y, m in MONTHS:
        first = date(y, m, 1)
        tag = f"{y}{m:02d}"
        invoice(f"AL-{tag}", "Alpha Ltd", first, 354000 if m == 10 else 118000, 24)
        invoice(f"BE-{tag}", "Beta Ltd", first, 177000, 25 if (y, m) < (2025, 5) else 85)
        invoice(f"GA-{tag}", "Gamma Stores", first, 59000, 24)
        ledger(date(y, m, 7), "Salaries", "Staff", "Salaries", "Monthly salary", "expense", 120000)
        ledger(date(y, m, 5), "Workshop rent", "Landlord LLP", "Rent", "Workshop rent", "expense", 30000)
        ledger(date(y, m, 9), "Yarn", "Yarn Mills", "Raw Materials", "Yarn", "expense", 60000)
        # 20 Oct 2024, 20 Apr and 20 Jul 2025 are Sundays; June 2025 is paid on the 27th
        due = date(y, m, 20)
        ledger(date(y, m, roll.get(due, 20)), f"GST challan {tag}", "GST Dept",
               "GST Payment", "", "expense", 30000)
        pf = date(y, m, 15)
        pf_day = 16 if pf == date(2025, 8, 15) or pf.weekday() == 6 else 15
        ledger(date(y, m, pf_day), f"PF challan {tag}", "EPFO", "PF Contribution", "", "expense", 9000)
    ledger(date(2025, 6, 27), "GST interest for late payment", "GST Dept", "GST Payment", "", "expense", 150)
    ledger(date(2025, 3, 10), "CHQ DEP 100 GAMMA STORES", "Gamma Stores", "Product Sales", "Cheque", "income", 41300)
    ledger(date(2025, 3, 13), "CHQ RETURN 100 GAMMA STORES", "Gamma Stores", "", "", "expense", 41300)
    ledger(date(2025, 3, 13), "Cheque return charges", "Own Bank", "Bank Charges", "", "expense", 590)
    ledger(date(2025, 3, 25), "NEFT GAMMA STORES", "Gamma Stores", "Product Sales", "Cheque", "income", 41300)
    ledger(date(2025, 10, 6), "CHQ DEP 200 DELTA MART", "Delta Mart", "Product Sales", "Cheque", "income", 47200)
    ledger(date(2025, 10, 9), "CHQ RETURN 200 DELTA MART", "Delta Mart", "", "", "expense", 47200)
    ledger(date(2025, 7, 19), "Boiler repair", "Boiler Works", "Repairs", "Boiler", "expense", 91000)
    (inp / "invoices.csv").write_text("\n".join(inv) + "\n", encoding="utf-8")
    (inp / "transactions.csv").write_text("\n".join(led) + "\n", encoding="utf-8")
    (inp / "company_profile.json").write_text(json.dumps({
        "company_name": "Example Co", "currency": "INR", "opening_cash": 900000,
        "data_period": {"start": START.isoformat(), "end": END.isoformat()},
        "tax": {"gst_rate_on_sales": 0.18, "gst_due_day": 20, "pf_due_day": 15}}), encoding="utf-8")


def run(change=None) -> tuple:
    """Run the planted company with a changed profile; returns (context, CFO report)."""
    style = get_number_format()
    logging.disable(logging.CRITICAL)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "input"
            inp.mkdir()
            write_company(inp)
            f = inp / "company_profile.json"
            f.write_text(json.dumps({**json.loads(f.read_text(encoding="utf-8")), **(change or {})}), encoding="utf-8")
            ctx = run_pipeline(Config.load(inp, Path(tmp) / "output"))
            return ctx, (Path(tmp) / "output" / "reports" / "cfo_report.md").read_text(encoding="utf-8")
    finally:
        logging.disable(logging.NOTSET)
        set_number_format(style)


class CalendarTest(unittest.TestCase):
    def test_default_depends_on_the_country(self) -> None:
        india, us, gulf = WorkCalendar("IN"), WorkCalendar("US"), WorkCalendar("SA")
        self.assertIsNone(india.day_off("2025-07-19"))                         # 3rd Saturday
        self.assertEqual(india.day_off("2025-07-26"), ("weekend", "Saturday"))  # 4th Saturday
        self.assertEqual(india.day_off("2025-08-15"), ("holiday", "Independence Day"))
        self.assertEqual(us.day_off("2025-07-19"), ("weekend", "Saturday"))
        self.assertIsNone(us.day_off("2025-08-15"))
        self.assertEqual(gulf.day_off("2025-07-18"), ("weekend", "Friday"))
        self.assertIsNone(gulf.day_off("2025-07-20"))

    def test_the_profile_replaces_the_default(self) -> None:
        c = WorkCalendar("IN", ["Sunday"], [{"date": "2025-10-21", "name": "Diwali"}, "05-01"])
        self.assertIsNone(c.day_off("2025-07-26"))
        self.assertEqual(c.day_off("2025-10-21"), ("holiday", "Diwali"))
        self.assertEqual(c.day_off("2026-05-01"), ("holiday", "holiday"))
        self.assertIsNone(c.day_off("2025-08-15"))
        self.assertEqual(str(c.working_day("2025-10-21").date()), "2025-10-22")
        self.assertEqual(WorkCalendar("IN", [], []).day_off("2025-07-20"), None)

    def test_country_tax_name_and_due_days_come_from_the_profile(self) -> None:
        def load(**extra) -> Config:
            with tempfile.TemporaryDirectory() as d:
                Path(d, "company_profile.json").write_text(json.dumps({
                    "company_name": "A", "opening_cash": 1, "data_period": {"start": "2025-01-01", "end": "2025-12-31"},
                    **extra}), encoding="utf-8")
                return Config.load(Path(d), Path(d))
        a = load(currency="INR", tax={"gst_rate_on_sales": 0.18, "gst_due_day": 20, "pf_due_day": 15})
        self.assertEqual((a.country, a.tax_name, a.statutory_due_days), ("IN", "GST", {"GST": 20, "PF": 15}))
        b = load(currency="EUR", headquarters="Berlin, Germany", vat_rate=0.19)
        self.assertEqual((b.country, b.tax_name), ("DE", "VAT"))
        self.assertEqual(load(currency="USD").tax_name, "sales tax")
        for bad in ({"weekend_days": ["Funday"]}, {"statutory_due_days": {"GST": 40}}, {"reversal_window_days": -1},
                    {"country": "Atlantis"}, {"holidays": ["2025-13-01"]}):
            with self.assertRaises(SettingsError):
                load(currency="INR", **bad)


class PlantedCompanyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx, cls.report = run()

    def test_bounced_payments_are_paired_with_the_same_customer(self) -> None:
        rows = {r["customer"]: r for r in self.ctx.documents["bounced"]}
        self.assertEqual(set(rows), {"Gamma Stores", "Delta Mart"})
        self.assertEqual((rows["Gamma Stores"]["replaced_on"], rows["Delta Mart"]["replaced_on"]), ("2025-03-25", None))
        self.assertEqual(rows["Gamma Stores"]["bank_charges"], 590)
        tx = self.ctx.transactions
        self.assertEqual(float(tx.loc[rows["Delta Mart"]["rows"], "amount"].sum()), 0.0)
        self.assertEqual(set(tx.loc[rows["Delta Mart"]["rows"], "flow"]), {"operating_revenue"})
        found = next(f for f in self.ctx.documents["findings"] if f["kind"] == "bounced_payments")
        self.assertEqual(found["amount"], 47200)                               # only what is still owed

    def test_only_the_late_statutory_payment_is_reported(self) -> None:
        rows = self.ctx.documents["late_statutory"]
        self.assertEqual([(r["name"], r["due"], r["paid"], r["days_late"], r["amount"], r["interest"]) for r in rows],
                         [("GST", "2025-06-20", "2025-06-27", 7, 30000, 150)])

    def test_every_planted_fact_is_in_the_scored_dataset(self) -> None:
        self.assertNotRegex(self.report, r"(?i)sales tax")
        self.assertIn("Cash basis incl. GST", self.report)

    def test_windows_and_due_dates_are_settings(self) -> None:
        ctx, report = run({"reversal_window_days": 2, "statutory_due_days": {"GST": 28}, "sales_tax_name": "Levy"})
        self.assertEqual(ctx.documents["bounced"], [])                         # returned after 3 days
        self.assertEqual(ctx.documents["late_statutory"], [])
        self.assertIn("incl. Levy", report)

    def test_the_first_recommendation_has_a_measured_impact(self) -> None:
        st = self.ctx.results["strategy"]
        self.assertGreater(st["recommendations"][0]["evidence_impact"], 0)
        self.assertTrue(FinancialStrategyAgent._first_ok(st["recommendations"], st["risks"])[0])


class WorkingCapitalTest(unittest.TestCase):
    def docs(self, last_stock: float) -> dict:
        months = [str(p) for p in pd.period_range("2024-01", "2025-06", freq="M")]
        # stock is high every June: only a June above last June is unusual
        stock = [300.0 if m.endswith("-06") else 100.0 for m in months[:-1]] + [last_stock]
        return {"pnl": {"cost_of_goods": {"monthly": [{"month": m, "closing_stock": v, "cogs": 100.0}
                                                      for m, v in zip(months, stock)]}}}

    def test_a_seasonal_level_is_normal_and_a_level_above_it_is_not(self) -> None:
        self.assertEqual(measure(self.docs(310.0), 0.2)[0]["state"], "normal")
        above = measure(self.docs(450.0), 0.2)[0]
        self.assertEqual((above["state"], above["amount_outside_usual"]), ("above", 150.0))
        self.assertEqual(measure(self.docs(100.0), 0.2)[0]["state"], "below")

    def test_each_level_outside_normal_gets_a_recommendation(self) -> None:
        def recs(metric, state):
            x = {"metric": metric, "state": state, "days": 50.0, "usual_days": 30.0, "amount_outside_usual": 900.0, "tax": "",
                 "compared_with": "the same month last year"}
            return FinancialStrategyAgent._working_capital({"working_capital": [x]}, [], "")
        for metric in ("receivable", "stock", "payable"):
            self.assertEqual(recs(metric, "above")[0]["impact_amount"], 900.0)
            self.assertEqual(recs(metric, "normal"), [])

    def test_receivables_are_not_counted_twice(self) -> None:
        collect = {"title": "Collect overdue invoices", "rationale": "", "linked_risks": []}
        x = {"metric": "receivable", "state": "above", "days": 50.0, "usual_days": 30.0, "amount_outside_usual": 9.0, "tax": "",
             "compared_with": "last year"}
        self.assertEqual(FinancialStrategyAgent._working_capital({"working_capital": [x]}, [collect], ""), [])
        self.assertEqual(collect["linked_risks"], ["Receivable days above normal"])


if __name__ == "__main__":
    unittest.main()
