"""Judgement in unusual-transaction and revenue-anomaly detection: planned / periodic spend against its own
history, severity from independent warning signs, inflows only against the same customer, revenue drops per
stream linked to churned customers and fallen channels.

Run:  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import logging
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vcfo.agents.data_analyst import _vague  # noqa: E402
from vcfo.config import Config, SettingsError  # noqa: E402
from vcfo.orchestrator import run_pipeline  # noqa: E402
from vcfo.utils import get_number_format, set_number_format  # noqa: E402

MONTHS = [(y, m) for y in (2025, 2026) for m in range(1, 13)]


def _profile(inp: Path, **extra) -> None:
    prof = {"company_name": "Example Co", "currency": "INR", "opening_cash": 5000000,
            "data_period": {"start": "2025-01-01", "end": "2026-12-31"}, **extra}
    (inp / "company_profile.json").write_text(json.dumps(prof), encoding="utf-8")


def write_ledger(inp: Path) -> None:
    led = ["date,txn_id,description,counterparty,category,sub_category,type,amount,payment_method,reference_id"]
    n = 0

    def row(d: date, desc, cp, cat, sub, typ, amt, ref=""):
        nonlocal n
        n += 1
        led.append(f"{d.isoformat()},T{n:05d},{desc},{cp},{cat},{sub},{typ},{amt},NEFT,{ref}")

    for k, (y, m) in enumerate(MONTHS):
        # recurring costs; ads and the SaaS tool are never round figures
        row(date(y, m, 25), "Salaries", "Staff", "Salaries", "Monthly salary", "expense", 300000)
        row(date(y, m, 5), "Office rent", "Landlord LLP", "Rent", "Office rent", "expense", 80000)
        row(date(y, m, 9), "Monthly bookkeeping", "Ledger CAs", "Other", "Accounting fees", "expense", 30000)
        ads = 412345 if (y, m) == (2026, 7) else 100000 + 1237 * k             # July 2026 spike
        row(date(y, m, 14), f"Search ads {y}-{m:02d}", "AdNet", "Marketing", "Paid search", "expense", ads)
        tool = 20137 if (y, m) < (2026, 4) else 30137                          # price rise: a new level
        row(date(y, m, 12), "Team workspace", "ToolCo", "Software", "Productivity", "expense", tool)
        # customers (invoice-style references) and an online-store channel
        alpha = 400000 if (y, m) == (2025, 10) else 100000 + 1237 * k         # one unusually large receipt
        row(date(y, m, 3), "Payment received", "Alpha Ltd", "Subscription Revenue", "Customer collection",
            "income", alpha, f"A-{y}{m:02d}")
        row(date(y, m, 3), "Payment received", "Beta Ltd", "Subscription Revenue", "Customer collection",
            "income", 50000 + 511 * k, f"B-{y}{m:02d}")
        if (y, m) <= (2025, 7):                       # Zeta leaves in Aug 2025 while Eta joins: total still rises
            row(date(y, m, 6), "Payment received", "Zeta Ltd", "Subscription Revenue", "Customer collection",
                "income", 20000, f"Z-{y}{m:02d}")
        if (y, m) >= (2025, 8):
            row(date(y, m, 6), "Payment received", "Eta Ltd", "Subscription Revenue", "Customer collection",
                "income", 30000, f"E-{y}{m:02d}")
        if (y, m) < (2026, 6):                                                 # Gamma and Delta churn in June 2026
            row(date(y, m, 4), "Payment received", "Gamma Ltd", "Subscription Revenue", "Customer collection",
                "income", 60000 + 713 * k, f"G-{y}{m:02d}")
            row(date(y, m, 4), "Payment received", "Delta Ltd", "Subscription Revenue", "Customer collection",
                "income", 40000 + 391 * k, f"D-{y}{m:02d}")
        # seasonal power bill: every July is double; a hosting bill with a spike each November and a price
        # rise (10,000 -> 15,000) in Feb 2026, so Nov 2026 must be compared with Nov 2025 scaled by +50%
        row(date(y, m, 13), "Power bill", "Power Co", "Utilities", "Power", "expense",
            (40000 if (y, m) == (2025, 7) else 41000) if m == 7 else 20000 + (k % 3) * 100)
        cloud = 15000 if (y, m) >= (2026, 2) else 10000 + (k % 3) * 50
        if m == 11:
            cloud = 30000 if y == 2025 else 42000
        row(date(y, m, 13), "Hosting bill", "Cloud Co", "Utilities", "Hosting", "expense", cloud)
        orders = 6 if m == 9 else 20 + k % 4                  # the channel falls every September (seasonal)
        for j in range(orders):
            row(date(y, m, 1 + j), f"Online order {y}{m:02d}{j:02d}", "WebShop online orders", "Self-serve Sales",
                "Online subscription", "income", 1000 + 7 * j, f"ORD{y}{m:02d}{j:02d}")

    # planned / periodic spend (all on weekdays)
    row(date(2025, 4, 10), "Group health insurance", "SafeCover", "Insurance", "Insurance", "expense", 300000)
    row(date(2026, 4, 10), "Group health insurance", "SafeCover", "Insurance", "Insurance", "expense", 330000)
    row(date(2025, 3, 11), "Trade show stall", "EventCo", "Marketing", "Events", "expense", 200000)
    row(date(2026, 3, 10), "Conference sponsorship", "EventCo", "Marketing", "Events", "expense", 600000)  # +200%
    # one-time implementation fees from several customers: Beta's is large, but it has no history of its own
    for d, cust, amt in [(date(2025, 2, 17), "Alpha Ltd", 50000), (date(2025, 3, 17), "Gamma Ltd", 55000),
                         (date(2025, 4, 17), "Delta Ltd", 45000), (date(2025, 5, 16), "Epsilon Ltd", 52000),
                         (date(2025, 6, 17), "Beta Ltd", 300000)]:
        row(d, "Implementation fee", cust, "Implementation Services", "Customer collection", "income", amt)
    # many warning signs at once: new payee, round, Saturday, vague, far above the category
    row(date(2025, 11, 22), "Misc payment", "Unknown Traders", "Other", "Miscellaneous", "expense", 475000)
    # a new payee paid a large multiple of 50,000 on a weekday, with a clear description
    row(date(2026, 2, 11), "Strategy advisory engagement", "New Advisors LLP", "Other", "Advisory", "expense",
        500000)
    (inp / "transactions.csv").write_text("\n".join(led) + "\n", encoding="utf-8")


class AnomalyJudgementTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._fmt = get_number_format()
        cls._tmp = tempfile.TemporaryDirectory()
        inp = Path(cls._tmp.name) / "input"
        inp.mkdir()
        write_ledger(inp)
        _profile(inp)
        cls.out = Path(cls._tmp.name) / "output"
        logging.getLogger("vcfo").disabled = True
        try:
            cls.ctx = run_pipeline(Config.load(inp, cls.out))
        finally:
            logging.getLogger("vcfo").disabled = False
        cls.fs = cls.ctx.results["financial_summary"]
        cls.flagged = {(a["date"], a["description"]): a for a in cls.fs["anomalies"]}
        cls.cleared = {(c["date"], c["description"]): c for c in cls.fs["anomalies_cleared"]}

    @classmethod
    def tearDownClass(cls) -> None:
        set_number_format(cls._fmt)
        cls._tmp.cleanup()

    # ---- 1. planned / periodic spend against its own history
    def test_planned_items_within_their_history_are_expected(self) -> None:
        self.assertNotIn(("2025-03-11", "Trade show stall"), self.flagged)
        for key in [("2025-04-10", "Group health insurance"), ("2026-04-10", "Group health insurance")]:
            self.assertNotIn(key, self.flagged)
            self.assertIn(key, self.cleared)
        self.assertIn("+10%", self.cleared[("2026-04-10", "Group health insurance")]["why"])
        self.assertIn("first payment in a planned sub-category",
                      self.cleared[("2025-04-10", "Group health insurance")]["why"])

    def test_planned_item_above_its_history_is_flagged(self) -> None:
        a = self.flagged[("2026-03-10", "Conference sponsorship")]
        self.assertEqual(a["signals"], ["size outlier"])
        self.assertEqual(a["severity"], "medium")
        self.assertIn("200% above the largest earlier 'Events' payment", a["reason"])

    def test_a_repeated_new_amount_is_a_recurring_cost_change_not_an_anomaly(self) -> None:
        self.assertFalse([a for a in self.fs["anomalies"] if a["description"] == "Team workspace"])
        cc = [c for c in self.fs["recurring_cost_changes"] if c["description"] == "Team workspace"]
        self.assertEqual(len(cc), 1)                                   # reported once
        c = cc[0]
        self.assertEqual((c["date"], c["previous_level"], c["new_amount"]), ("2026-04-12", 20137.0, 30137.0))
        self.assertEqual(c["repeated_by"], [30137.0, 30137.0])
        summary = (self.out / "insights" / "financial_summary.md").read_text(encoding="utf-8")
        self.assertIn("Recurring costs changed", summary)

    def test_a_spike_that_is_not_repeated_stays_an_anomaly(self) -> None:
        self.assertIn(("2026-07-14", "Search ads 2026-07"), self.flagged)
        self.assertFalse([c for c in self.fs["recurring_cost_changes"] if c["description"].startswith("Search ads")])

    def test_only_earlier_payments_are_used(self) -> None:
        # the spike is judged on the 12 payments before it; changing what comes after cannot change its z-score
        a = self.flagged[("2026-07-14", "Search ads 2026-07")]
        self.assertIn("this payee's 12 earlier payments", a["reason"])
        self.assertNotIn("nearest", a["reason"])

    # ---- 2. severity = number of independent signals
    def test_two_or_more_signals_are_high(self) -> None:
        a = self.flagged[("2025-11-22", "Misc payment")]
        self.assertEqual(set(a["signals"]), {"size outlier", "new payee", "weekend", "vague description"})
        self.assertEqual((a["signal_count"], a["severity"]), (4, "high"))
        self.assertEqual(self.fs["anomalies"][0]["description"], "Misc payment")     # most signals first

    def test_a_single_extreme_signal_is_high_on_its_own(self) -> None:
        a = self.flagged[("2026-07-14", "Search ads 2026-07")]
        self.assertEqual((a["signals"], a["severity"]), (["size outlier"], "high"))
        self.assertIn("earlier payments", a["reason"])
        self.assertTrue(a["extreme"].startswith("robust z"))
        self.assertGreater(float(a["extreme"].split()[2]), 10)
        self.assertIn("HIGH on its own", a["reason"])

    def test_one_ordinary_signal_is_medium(self) -> None:
        a = self.flagged[("2026-03-10", "Conference sponsorship")]     # planned: judged on its history, not z
        self.assertEqual((a["signals"], a["severity"], a["extreme"]), (["size outlier"], "medium", None))

    # ---- round amounts: multiples of 50,000, or unusual for the payee
    def test_round_amount_is_a_50000_multiple_for_every_payee(self) -> None:
        self.assertNotIn("round amount", self.flagged[("2025-11-22", "Misc payment")]["signals"])  # 4,75,000, new
        # 6,00,000 is a multiple of 50,000, but round amounts are normal for events
        self.assertNotIn("round amount", self.flagged[("2026-03-10", "Conference sponsorship")]["signals"])
        a = self.flagged[("2026-02-11", "Strategy advisory engagement")]
        self.assertEqual(set(a["signals"]), {"size outlier", "new payee", "round amount"})
        self.assertIn("a multiple of ₹50,000", a["reason"])

    # ---- revenue lost from each customer, even when total revenue rises
    def test_customer_losses_are_reported_monthly_and_flagged_above_5_percent(self) -> None:
        cl = self.fs["customer_losses"]
        aug = next(m for m in cl["by_month"] if m["month"] == "2025-08")
        self.assertGreater(aug["total_revenue_change"], 0)                     # total revenue rose ...
        z = next(r for r in aug["losses"] if r["customer"] == "Zeta Ltd")     # ... and Zeta's loss is still shown
        self.assertEqual((z["kind"], z["lost"], z["flagged"]), ("churned", 20000, True))
        self.assertAlmostEqual(z["share_of_recurring"], 20000 / aug["recurring_revenue_previous"], places=4)
        self.assertGreater(z["share_of_recurring"], 0.05)
        self.assertIn(("2025-08", "Zeta Ltd"), {(r["month"], r["customer"]) for r in cl["flagged"]})
        self.assertGreaterEqual(cl["flagged_while_revenue_rose"], 1)
        self.assertNotIn("WebShop online orders", {r["customer"] for m in cl["by_month"] for r in m["losses"]})
        jun = next(m for m in cl["by_month"] if m["month"] == "2026-06")
        self.assertEqual({r["customer"] for r in jun["losses"] if r["kind"] == "churned"}, {"Gamma Ltd", "Delta Ltd"})

    def test_a_month_with_unusual_total_churn_is_flagged_without_a_single_large_loss(self) -> None:
        cl = self.fs["customer_losses"]
        months = {m["month"]: m for m in cl["churn_months_flagged"]}
        jun = months["2026-06"]                         # Gamma and Delta leave together
        self.assertEqual(set(jun["customers"]), {"Gamma Ltd", "Delta Ltd"})
        self.assertGreaterEqual(jun["robust_z"], 3.0)
        by = {m["month"]: m for m in cl["by_month"]}
        self.assertAlmostEqual(by["2026-06"]["churned_total"], sum(r["lost"] for r in by["2026-06"]["losses"]
                                                                   if r["kind"] == "churned"), places=2)
        self.assertNotIn("2025-05", months)             # an ordinary month is not flagged

    def test_customer_loss_threshold_alone_misses_a_spread_out_churn_month(self) -> None:
        from vcfo.agents.data_analyst import FinancialDataAnalystAgent as A
        rows = []
        months = [f"2025-{m:02d}" for m in range(1, 13)]
        for i in range(40):                               # 40 customers at 10,000 a month
            for k, m in enumerate(months):
                if not (i < 8 and k >= 9):                # eight of them (2.5% each) all leave in October
                    rows.append({"month": m, "stream": "Sub", "party": f"C{i}", "amount": 10000.0})
        import pandas as pd
        cl = A._customer_losses(pd.DataFrame(rows), "test", pd.PeriodIndex(months, freq="M"), set(), 0.05, 3.0)
        self.assertEqual(cl["flagged"], [])               # no single customer passes 5% ...
        self.assertEqual([m["month"] for m in cl["churn_months_flagged"]], ["2025-10"])   # ... the month does
        self.assertEqual(cl["churn_months_flagged"][0]["churned_total"], 80000)

    # ---- expenses against the same payee's same month last year
    def test_a_payment_in_line_with_the_same_month_last_year_is_not_flagged(self) -> None:
        self.assertIn(("2025-07-13", "Power bill"), self.flagged)          # no year of history yet
        self.assertNotIn(("2026-07-13", "Power bill"), self.flagged)
        c = self.cleared[("2026-07-13", "Power bill")]
        self.assertEqual(c["same_month_last_year"], 40000)
        self.assertIn("same month last year", c["why"])
        self.assertIn("+2%", c["why"])

    def test_same_month_last_year_is_scaled_by_a_recorded_cost_change(self) -> None:
        cc = [x for x in self.fs["recurring_cost_changes"] if x["description"] == "Hosting bill"]
        self.assertEqual([x["date"] for x in cc], ["2026-02-13"])
        self.assertIn(("2025-11-13", "Hosting bill"), self.flagged)
        self.assertNotIn(("2026-11-13", "Hosting bill"), self.flagged)     # 42,000 vs 30,000 x 1.5 = 45,000
        c = self.cleared[("2026-11-13", "Hosting bill")]
        self.assertEqual(c["same_month_last_year"], 30000)
        self.assertAlmostEqual(c["expected_after_cost_changes"], 30000 * 15000 / cc[0]["previous_level"], delta=0.01)
        self.assertGreater(42000, 30000 * 1.3)                              # would be flagged without the scaling
        self.assertIn("1 recorded cost change", c["why"])

    # ---- revenue drops against the same month last year
    def test_a_drop_matching_the_same_month_last_year_is_seasonal(self) -> None:
        drops = {(x["stream"], x["month"]): x for x in self.fs["revenue_drops"]}
        seasonal = {(x["stream"], x["month"]): x for x in self.fs["revenue_drops_seasonal"]}
        self.assertIn(("Self-serve Sales", "2025-09"), drops)                  # no Sep 2024 to compare with
        self.assertIsNone(drops[("Self-serve Sales", "2025-09")]["same_month_last_year"])
        self.assertNotIn(("Self-serve Sales", "2026-09"), drops)
        x = seasonal[("Self-serve Sales", "2026-09")]
        self.assertEqual(x["same_month_last_year"]["month"], "2025-09")
        self.assertIn("seasonal", x["why"])

    # ---- inflows only against the same customer's history
    def test_inflows_are_only_judged_against_the_same_customer(self) -> None:
        self.assertNotIn(("2025-06-17", "Implementation fee"), self.flagged)     # large, but no history of its own
        self.assertFalse([a for a in self.fs["anomalies"] if a["description"].startswith("Online order")])
        alpha = self.flagged[("2025-10-03", "Payment received")]
        self.assertIn("size outlier", alpha["signals"])
        self.assertIn("this customer's", alpha["reason"])

    # ---- 3. revenue drops per stream, linked to churn and channels
    def test_revenue_drop_is_linked_to_churned_customers(self) -> None:
        drops = {(x["stream"], x["month"]): x for x in self.fs["revenue_drops"]}
        x = drops[("Subscription Revenue", "2026-06")]
        self.assertEqual({c["customer"] for c in x["churned"]}, {"Gamma Ltd", "Delta Ltd"})
        self.assertTrue(all(c["resumed"] is None for c in x["churned"]))
        self.assertLessEqual(x["robust_z"], -3.0)
        self.assertAlmostEqual(x["churned_total"] + x["contracted_total"] + x["channels_total"]
                               + x["growth_offset"], x["change"], places=1)
        self.assertIn("churned", x["explanation"])

    def test_revenue_drop_is_linked_to_the_channel_that_fell(self) -> None:
        drops = {(x["stream"], x["month"]): x for x in self.fs["revenue_drops"]}
        x = drops[("Self-serve Sales", "2025-09")]
        self.assertEqual([c["channel"] for c in x["channels"]], ["WebShop online orders"])
        self.assertEqual(x["churned"], [])
        self.assertNotIn(("Self-serve Sales", "2025-10"), drops)               # the recovery is not a drop

    def test_reports_show_signals_cleared_items_and_revenue_drops(self) -> None:
        summary = (self.out / "insights" / "financial_summary.md").read_text(encoding="utf-8")
        report = (self.out / "reports" / "cfo_report.md").read_text(encoding="utf-8")
        self.assertIn("## Revenue anomalies", summary)
        self.assertIn("Checked and not flagged", summary)
        self.assertIn("4/5: size outlier, new payee, weekend, vague description", summary)
        self.assertIn("Revenue drops by stream", report)
        self.assertIn("## Revenue lost from customers", summary)
        self.assertIn("Revenue lost from customers", report)
        self.assertIn("Not flagged - the same month last year fell too", summary)


class SignalHelpersTest(unittest.TestCase):
    def test_vague_descriptions(self) -> None:
        self.assertTrue(_vague("Misc vendor payment - services", "Miscellaneous", "Sri Balaji Enterprises", ""))
        self.assertTrue(_vague("Payment - Nov", "", "Acme", ""))
        self.assertFalse(_vague("Payment - Nov", "", "Acme", "INV-001"))              # a reference says what it is
        self.assertFalse(_vague("Bank charges", "Bank charges", "HDFC Bank", ""))
        self.assertFalse(_vague("Group health insurance", "Insurance", "Suraksha General Insurance", ""))


class OutlierSpreadTest(unittest.TestCase):
    def test_spread_is_at_least_10_percent_of_the_median(self) -> None:
        from vcfo.analytics import robust_z_against
        flat = [1000.0] * 12
        self.assertEqual(robust_z_against(1300, flat, 0.10), 3.0)          # spread 100, not 0 (no infinity)
        self.assertEqual(robust_z_against(1000, flat, 0.10), 0.0)
        noisy = [800.0, 1000.0, 1200.0, 900.0, 1100.0, 1000.0, 950.0]      # robust spread above 10% of median
        self.assertAlmostEqual(robust_z_against(1500, noisy, 0.10), robust_z_against(1500, noisy), places=9)
        self.assertEqual(robust_z_against(1300, flat), float("inf"))        # without the floor


class AnomalySettingsTest(unittest.TestCase):
    def test_settings_are_validated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp)
            _profile(inp, planned_growth_tolerance=-0.1)
            with self.assertRaises(SettingsError):
                Config.load(inp, inp / "out")
            for bad in ({"extreme_z_threshold": 3.0}, {"round_amount_min": 0}, {"customer_loss_share": 1.5}):
                _profile(inp, **bad)
                with self.assertRaises(SettingsError):
                    Config.load(inp, inp / "out")
            _profile(inp, planned_subcategories=["retainer"], revenue_drop_z_threshold=2.5)
            cfg = Config.load(inp, inp / "out")
            self.assertEqual((cfg.planned_subcategories, cfg.revenue_drop_z_threshold), (["retainer"], 2.5))


if __name__ == "__main__":
    unittest.main()
