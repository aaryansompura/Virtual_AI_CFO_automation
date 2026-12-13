"""Labels from narration patterns, burn views, commitments-first cash plan, revenue drops by stream and channel."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from vcfo.agents.cash_flow import CashFlowAnalystAgent
from vcfo.agents.data_analyst import FinancialDataAnalystAgent
from vcfo.agents.forecasting import FinancialForecastingAgent
from vcfo.analytics import below_usual
from vcfo.cash_commitments import LAST_YEAR, _Plan, build_cash_plan, trend
from vcfo.subledgers import apply_pattern_labels


def labelled(rows):
    """rows: (description, amount, category)"""
    tx = pd.DataFrame(rows, columns=["description", "amount", "category"])
    tx["date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(range(len(tx)), unit="D")
    for c in ("linked_file", "classified_by", "reference_id", "counterparty"):
        tx[c] = ""
    tx["source"], tx["source_row"] = "bank.csv", range(len(tx))
    tx["classified_by"] = ["category" if c else "direction-fallback" for c in tx["category"]]
    tx["flow"], tx["std_category"], tx["unclassified"], tx["subcategory"] = "operating_expense", tx["category"], False, ""
    return tx


class PatternLabelTest(unittest.TestCase):
    @staticmethod
    def applied(rows, share=0.9, count=3):
        tx = labelled(rows)
        apply_pattern_labels(tx, share, count)
        return tx["category"].iloc[-1]

    def test_applied_at_the_minimum_count_and_not_below(self):
        rows = [(f"GST CHALLAN CPIN {i}", -100.0, "Duties") for i in range(1, 4)]
        blank = [("GST CHALLAN CPIN 99", -120.0, "")]
        self.assertEqual(self.applied(rows + blank), "Duties")
        self.assertNotEqual(self.applied(rows[:2] + blank), "Duties")

    def test_conflicting_labels_and_the_other_direction_do_not_count(self):
        blank = [("GST CHALLAN CPIN 99", -120.0, "")]
        mixed = [(f"GST CHALLAN CPIN {i}", -100.0, "Duties" if i % 2 else "Rent") for i in range(1, 9)]
        self.assertNotIn(self.applied(mixed + blank), ("Duties", "Rent"))
        self.assertEqual(self.applied(mixed[::2] + blank), "Duties")          # the same rows without the conflict
        refunds = [(f"GST CHALLAN CPIN {i}", 100.0, "Refunds") for i in range(1, 9)]
        self.assertNotEqual(self.applied(refunds + blank), "Refunds")

    def test_zero_count_switches_the_rule_off(self):
        rows = [(f"GST CHALLAN CPIN {i}", -100.0, "Duties") for i in range(1, 9)]
        self.assertNotEqual(self.applied(rows + [("GST CHALLAN CPIN 99", -120.0, "")], count=0), "Duties")


class BurnViewsTest(unittest.TestCase):
    def test_a_wider_view_with_lower_burn_fails_the_check(self):
        def view(gross, net, runway):
            return {"gross_burn": gross, "net_burn": net, "runway_months": runway}
        names = ("excluding_investing_and_one_offs", "including_investing_and_one_offs", "after_financing")
        good = dict(zip(names, (view(100, 10, 20), view(120, 30, 7), view(150, 60, 3))))
        self.assertTrue(CashFlowAnalystAgent._views_consistent(good)[0])
        # the old error: other income netted into the wider view only
        self.assertFalse(CashFlowAnalystAgent._views_consistent({**good, names[1]: view(120, 0, "infinite")})[0])


class BelowUsualTest(unittest.TestCase):
    def test_one_channel_falling_alone_is_found_and_a_shared_fall_is_not(self):
        x = np.array([100, 130, 90, 120, 45, 110.0])
        steady = np.array([500, 510, 490, 500, 505, 500.0])
        self.assertEqual(list(np.flatnonzero(below_usual(x, steady, x + steady, 0.25)[1])), [4])
        shared = np.array([500, 510, 490, 500, 210, 500.0])
        self.assertFalse(below_usual(x, shared, x + shared, 0.25)[1].any())

    def test_a_drop_is_reported_without_any_customer_churning_and_seasonal_falls_are_not(self):
        months = pd.period_range("2024-01", periods=20, freq="M")
        vol = [100, 120, 105, 125, 100, 118, 104, 122, 100, 120, 103, 124, 100, 119, 105, 121, 100, 120, 50, 120]
        rows = [{"month": str(m), "stream": s, "party": p, "amount": v * 1000.0} for i, m in enumerate(months)
                for s, p, v in (("Invoices", "Acme", 500), ("Bazaar", "Bazaar (many customers)", vol[i]))]
        f = pd.DataFrame(rows)
        total = f.groupby("month")["amount"].sum()
        total.index = pd.PeriodIndex(total.index, freq="M")
        agent = FinancialDataAnalystAgent.__new__(FinancialDataAnalystAgent)
        drops, _ = agent._revenue_drops(f, "test", months, total, {"Bazaar (many customers)"}, 3.0, "", 0.25, {})
        self.assertEqual([(d["stream"], d["month"], d["recovered"]) for d in drops], [("Bazaar", "2025-07", "2025-08")])
        self.assertEqual(drops[0]["churned"], [])
        f.loc[(f["month"] == "2024-07") & (f["stream"] == "Bazaar"), "amount"] = 50000.0
        again, seasonal = agent._revenue_drops(f, "test", months, total, {"Bazaar (many customers)"}, 3.0, "", 0.25, {})
        self.assertNotIn("2025-07", [d["month"] for d in again])
        self.assertIn("2025-07", [d["month"] for d in seasonal])


CFG = SimpleNamespace(stopped_paying_days=60, stream_drop_share=0.25, sales_tax_rate=0.1, opening_stock=None,
                      forecast_horizon=6)
EMPTY = pd.DataFrame({"target": pd.Series(dtype=str), "party": pd.Series(dtype=str), "amount": pd.Series(dtype=float),
                      "net": pd.Series(dtype=float), "doc_date": pd.Series(dtype="datetime64[ns]")})


def company(months=16):
    """Invoices of 1,100 (tax 100) paid after 45 days; bills of 550 (tax 50) due in 30 days, paid 40 days after issue;
    sales tax of 50 paid the next month; a loan instalment of 20."""
    start = pd.Timestamp("2024-01-01")
    inv, bills, rows = [], [], []
    for i in range(months):
        d = start + pd.DateOffset(months=i)
        inv.append([f"S{i}", "Acme", 1100.0, 1000.0, d + pd.Timedelta(days=9), d + pd.Timedelta(days=39)])
        bills.append([f"B{i}", "Mill", 550.0, 500.0, d + pd.Timedelta(days=4), d + pd.Timedelta(days=34)])
        rows += [(d + pd.Timedelta(days=54), 1100.0, f"S{i}", "operating_revenue", "Sales"),
                 (d + pd.Timedelta(days=44), -550.0, f"B{i}", "operating_expense", "Purchases"),
                 (d + pd.DateOffset(months=1, days=19), -50.0, "", "operating_expense", "GST paid"),
                 (d + pd.Timedelta(days=1), -20.0, "", "financing", "Loan")]
    end = start + pd.DateOffset(months=months)
    cols = ["doc_id", "party", "amount", "net", "doc_date", "due_date"]
    docs = [{"file": "i.csv", "kind": "receivable", "credits": EMPTY, "frame": pd.DataFrame(inv, columns=cols)},
            {"file": "b.csv", "kind": "payable", "credits": EMPTY, "frame": pd.DataFrame(bills, columns=cols)}]
    tx = pd.DataFrame([r for r in rows if r[0] < end], columns=["date", "amount", "reference_id", "flow", "category"])
    tx["month"], tx["linked_file"], tx["one_off"] = tx["date"].dt.to_period("M"), "", False
    due = [end + pd.DateOffset(months=i, days=1) for i in range(12)]
    subs = {"loan": {"file": "l.csv", "info": {}, "frame": pd.DataFrame(
        {"date": [start + pd.DateOffset(months=i, days=1) for i in range(months)] + due, "emi": 20.0})}}
    return docs, subs, tx, tx[tx["reference_id"] != ""], end


class CashPlanTest(unittest.TestCase):
    def setUp(self):
        self.docs, self.subs, self.tx, self.pay, self.end = company()

    def layers(self, bills="due"):
        p = _Plan(self.docs, self.subs, self.tx, self.pay, {"sales_tax_rate": 0.1}, CFG, self.end, 6, bills).build()
        return p, {x["name"]: x for x in p.layers}

    def test_open_documents_fall_in_their_own_month(self):
        p, x = self.layers()
        # the last invoice is paid 45 days after issue; the last bill (and nothing else) is still unpaid
        self.assertAlmostEqual(sum(x["Open invoices"]["amounts"]),
                               1100.0 * (16 - self.pay["reference_id"].str.startswith("S").sum()))
        self.assertAlmostEqual(sum(x["Open supplier bills"]["amounts"]), p.facts["payables"]["outstanding"])
        self.assertAlmostEqual(p.facts["payables"]["outstanding"],
                               550.0 * (16 - self.pay["reference_id"].str.startswith("B").sum()))
        self.assertEqual(list(x["Loan instalments"]["amounts"]), [20.0] * 6)

    def test_overdue_bills_are_due_at_once_but_later_at_the_usual_delay(self):
        late = self.docs[1]["frame"]
        late.loc[late["doc_id"] == "B15", "due_date"] = self.end - pd.Timedelta(days=10)
        _, x = self.layers()
        self.assertGreaterEqual(x["Open supplier bills"]["amounts"][0], 550.0)

    def test_sales_tax_is_paid_the_month_after_the_sale(self):
        p, x = self.layers()
        self.assertEqual(p.facts["sales_tax"]["median_gap_to_paid"], 0.0)
        self.assertAlmostEqual(x["Sales tax on last month's sales"]["amounts"][0], 50.0)
        self.assertEqual(x["Sales tax on new sales"]["amounts"][0], 0.0)

    def test_purchases_follow_forecast_sales(self):
        _, x = self.layers()
        self.assertEqual(x["New supplier bills"]["kind"], "trend")
        self.assertAlmostEqual(x["New supplier bills"]["amounts"][-1], 550.0, delta=30)

    def test_every_row_has_one_layer_and_no_payment_is_repeated_as_a_running_cost(self):
        p, x = self.layers()
        self.assertEqual(p.facts["rows_without_layer"], 0)
        self.assertNotIn("Other running costs", x)
        self.assertNotIn("Owner drawings and interest", x)

    def test_a_past_plan_does_not_use_later_documents_or_payments(self):
        cut = pd.Timestamp("2025-02-01")
        a = _Plan(self.docs, self.subs, self.tx, self.pay, {"sales_tax_rate": 0.1}, CFG, cut, 3).build()
        docs = [{**d, "frame": d["frame"][d["frame"]["doc_date"] < cut]} for d in self.docs]
        b = _Plan(docs, self.subs, self.tx[self.tx["date"] < cut], self.pay[self.pay["date"] < cut],
                  {"sales_tax_rate": 0.1}, CFG, cut, 3).build()
        self.assertEqual([(i["name"], list(np.round(i["amounts"], 4))) for i in a.layers],
                         [(i["name"], list(np.round(i["amounts"], 4))) for i in b.layers])

    def test_no_plan_without_dated_commitments(self):
        months = [str(m) for m in pd.period_range("2024-01", periods=16, freq="M")]
        self.assertIsNone(build_cash_plan(self.docs[:1], {}, self.tx, self.pay, None, CFG, months))
        self.assertIsNone(build_cash_plan([], self.subs, self.tx, self.pay, None, CFG, months))
        self.assertIsNotNone(build_cash_plan(self.docs, self.subs, self.tx, self.pay, None, CFG, months))

    def test_last_year_x_growth_is_chosen_only_when_it_wins_the_backtest(self):
        season = np.array([50, 50, 60, 60, 70, 80, 100, 140, 200, 260, 220, 90.0])
        self.assertEqual(trend(np.concatenate([season, season * 1.2])[:20], 6)["model"], LAST_YEAR)
        self.assertNotEqual(trend(np.full(17, 100.0), 6)["model"], LAST_YEAR)      # under 18 months: not offered

    def test_slipped_commitments_move_cash_without_losing_any(self):
        h = 4
        side = {"forecast": np.full(h, 100.0), "trend_sd": np.zeros(h), "slip_sd": np.array([30.0, 0, 0, 0])}
        none = {"forecast": np.zeros(h), "trend_sd": np.zeros(h), "slip_sd": np.zeros(h)}
        mc = FinancialForecastingAgent._monte_carlo_plan({"carry": 0.0, "usual": None}, side, none, np.zeros(h), 0.0,
                                                         500, 1, 0.0)
        self.assertLess(mc["cash_p50"][0], 100.0)
        self.assertAlmostEqual(mc["cash_p10"][1], 200.0)
        self.assertAlmostEqual(mc["cash_p90"][1], 200.0)


if __name__ == "__main__":
    unittest.main()
