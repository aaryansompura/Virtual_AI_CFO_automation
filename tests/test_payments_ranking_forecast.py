"""Chronic late payers vs customers who stopped paying, receivables triggers, evidence x confidence ranking,
seasonal models in the backtest, receipts forecast from issued invoices, evidence-only executive summary.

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

import numpy as np  # noqa: E402

from vcfo.agents.cfo_report import CFOReportingAgent  # noqa: E402
from vcfo.agents.forecasting import FinancialForecastingAgent  # noqa: E402
from vcfo.config import Config  # noqa: E402
from vcfo.forecasting_models import forecast_series  # noqa: E402
from vcfo.orchestrator import run_pipeline  # noqa: E402
from vcfo.utils import get_number_format, set_number_format  # noqa: E402

MONTHS = [(y, m) for y in (2024, 2025) for m in range(1, 13)]   # wholly in the past: rows dated after today
END = date(2025, 12, 31)                                         # are dropped as scheduled, not actual


def write_company(inp: Path) -> None:
    """Alpha pays 25 days after issue (early); Late Co always pays 45 days after the due date; Stopped Co paid
    40 days late until its March 2025 invoice, then stopped. Invoices are issued on the 1st, due in 30 days."""
    inv = ["invoice_id,customer,invoice_type,invoice_date,due_date,amount,payment_status,payment_date"]
    led = ["date,txn_id,description,counterparty,category,sub_category,type,amount,payment_method,reference_id"]
    n = 0

    def ledger(d: date, desc, cp, cat, sub, typ, amt, ref=""):
        nonlocal n
        n += 1
        led.append(f"{d.isoformat()},T{n:05d},{desc},{cp},{cat},{sub},{typ},{amt},NEFT,{ref}")

    def invoice(iid, cust, issued: date, amount, pay_after: int | None):
        paid = issued + timedelta(days=pay_after) if pay_after is not None else None
        paid = paid if paid and paid <= END else None
        inv.append(f"{iid},{cust},Subscription,{issued},{issued + timedelta(days=30)},{amount},"
                   f"{'Paid' if paid else 'Open'},{paid or ''}")
        if paid:
            ledger(paid, f"Payment received {iid}", cust, "Subscription Revenue", "Customer collection", "income",
                   amount, iid)

    for k, (y, m) in enumerate(MONTHS):
        first = date(y, m, 1)
        invoice(f"A-{y}{m:02d}", "Alpha Ltd", first, 200000 + 2000 * k, 25)
        invoice(f"L-{y}{m:02d}", "Late Co", first, 80000, 75)
        invoice(f"S-{y}{m:02d}", "Stopped Co", first, 60000, 70 if (y, m) <= (2025, 3) else None)
        ledger(date(y, m, 25), "Salaries", "Staff", "Salaries", "Monthly salary", "expense", 250000)
        ledger(date(y, m, 5), "Office rent", "Landlord LLP", "Rent", "Office rent", "expense", 30000)
        for desc, amt in (("Slack workspace", 8000), ("Zoom meetings", 6000), ("Notion team", 5000)):
            ledger(date(y, m, 12), desc, desc.split()[0], "Software", "Collaboration", "expense", amt)
    (inp / "invoices.csv").write_text("\n".join(inv) + "\n", encoding="utf-8")
    (inp / "transactions.csv").write_text("\n".join(led) + "\n", encoding="utf-8")
    prof = {"company_name": "Example Co", "currency": "INR", "opening_cash": 3000000,
            "data_period": {"start": "2024-01-01", "end": END.isoformat()}}
    (inp / "company_profile.json").write_text(json.dumps(prof), encoding="utf-8")


class PaymentsRankingForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._fmt = get_number_format()
        cls._tmp = tempfile.TemporaryDirectory()
        inp = Path(cls._tmp.name) / "input"
        inp.mkdir()
        write_company(inp)
        cls.out = Path(cls._tmp.name) / "output"
        logging.getLogger("vcfo").disabled = True
        try:
            cls.ctx = run_pipeline(Config.load(inp, cls.out))
        finally:
            logging.getLogger("vcfo").disabled = False
        r = cls.ctx.results
        cls.rc, cls.st, cls.fc = r["financial_summary"]["receivables"], r["strategy"], r["forecast"]
        cls.report = (cls.out / "reports" / "cfo_report.md").read_text(encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        set_number_format(cls._fmt)
        cls._tmp.cleanup()

    # ---- 4. payment behaviour
    def test_a_late_payer_who_stopped_is_on_both_lists_but_counted_once(self) -> None:
        pb = self.rc["payment_behaviour"]
        self.assertEqual([r["party"] for r in self.rc["stopped_paying"]], ["Stopped Co"])
        chronic = {r["party"]: r for r in pb["chronic_late_payers"]}
        self.assertEqual(set(chronic), {"Late Co", "Stopped Co"})                       # Stopped Co on both lists
        self.assertEqual(pb["also_stopped_paying"], ["Stopped Co"])
        late = chronic["Late Co"]
        self.assertEqual((late["median_days_late"], late["share_paid_late"]), (45.0, 1.0))
        self.assertEqual(late["cash_tied_up"], 80000 * 45 / 30)
        self.assertEqual(chronic["Stopped Co"]["cash_tied_up"], 0.0)                    # counted under stopped
        self.assertEqual(pb["chronic_cash_tied_up"], 80000 * 45 / 30)
        rec = next(r for r in self.st["recommendations"] if r["title"].startswith("Put chronic late payers"))
        self.assertNotIn("Stopped Co", rec["action"])
        summary = (self.out / "insights" / "financial_summary.md").read_text(encoding="utf-8")
        self.assertIn("counted under stopped paying", summary)

    # ---- 5. receivables triggers and ranking
    def test_receivables_triggers_are_listed(self) -> None:
        t = {x["trigger"]: x["fired"] for x in self.rc["triggers"]}
        self.assertEqual(t, {"share of revenue": True, "90+ days": True, "concentration": True,
                             "stopped paying": True})
        self.assertEqual(self.rc["risk"]["triggers_fired"], list(t))
        self.assertEqual(self.rc["risk"]["severity"], "high")
        self.assertIn("Triggers fired: share of revenue, 90+ days, concentration, stopped paying",
                      next(r for r in self.st["risks"] if r["risk"] == "Overdue receivables")["detail"])

    def test_recommendations_rank_by_evidence_impact_times_confidence(self) -> None:
        recs = self.st["recommendations"]
        order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        sev = {r["risk"]: order[r["severity"]] for r in self.st["risks"]}
        measured = [r for r in recs if r["evidence_impact"] and r["fired_risks"]]
        self.assertIn(recs[0], measured)                # first: the measured answer to the most severe risk
        self.assertEqual(min(sev[x] for x in recs[0]["fired_risks"]), min(sev[x] for r in measured for x in r["fired_risks"]))
        keys = [(order[r["priority"]], -r["score"]) for r in recs[1:]]
        self.assertEqual(keys, sorted(keys))
        for r in recs:
            self.assertAlmostEqual(r["score"], (r["evidence_impact"] or 0) * r["confidence"], places=1)
        audit = next(r for r in recs if r["title"].startswith("Audit"))
        self.assertEqual((audit["evidence"], audit["evidence_impact"], audit["score"]), ("assumed", 0.0, 0.0))
        self.assertGreater(audit["assumed_impact"], 0)

    def test_material_evidence_based_recommendation_on_a_fired_risk_is_at_least_high(self) -> None:
        late = next(r for r in self.st["recommendations"] if r["title"].startswith("Put chronic late payers"))
        self.assertEqual(late["evidence_impact"], 120000)
        self.assertGreater(late["evidence_impact"], late["materiality_threshold"])
        self.assertEqual((late["priority_before_rule"], late["priority"]), ("medium", "high"))
        self.assertIn("Overdue receivables", late["fired_risks"])

    # ---- 6. forecast
    def test_seasonal_models_take_part_in_the_backtest_with_24_months(self) -> None:
        scores = self.fc["methodology"]["expense_model"]["candidate_scores"]
        self.assertIn("seasonal_holt", scores)
        self.assertIn("seasonal_naive", scores)

    def test_receipts_from_issued_invoices_use_each_customers_days_to_pay(self) -> None:
        rec = self.fc["receipts_from_issued_invoices"]
        # Alpha's December invoice is paid on Dec 26 (inside the period); Late Co's November (Nov 1 + its 75
        # days to pay = Jan 15) and December (Dec 1 + 75 days = Feb 14) invoices are open; Stopped Co left out
        self.assertEqual(rec["expected_by_month"], {"2026-01": 80000.0, "2026-02": 80000.0})
        self.assertEqual(rec["at_risk_stopped_paying"], 9 * 60000)
        # always its own near-term line, whichever method is chosen
        self.assertEqual([m["revenue"]["expected_from_open_invoices"] for m in self.fc["monthly_forecast"][:3]],
                         [80000, 80000, 0])
        self.assertIn("Near term - expected from invoices already issued", self.report)
        self.assertIn("Near term:", self.report.split("## 2. Financial performance")[0])
        for m in self.fc["monthly_forecast"]:
            rv = m["revenue"]
            if rv["method"] == "invoice_receipts":
                self.assertAlmostEqual(rv["forecast"], rv["expected_from_open_invoices"] + rv["from_new_invoices"]
                                       + rv["no_invoice"], delta=0.05)

    def test_methods_are_scored_on_6_plus_rolling_periods_per_band_and_chosen_per_band(self) -> None:
        sel = self.fc["methodology"]["revenue_selection"]
        self.assertEqual(len(sel["origins"]), 11)                       # Feb 2025 .. Dec 2025, 13+ months each
        self.assertIn("invoice_receipts", sel["scores"])
        self.assertIn("seasonal_naive", sel["scores"])
        for x in sel["scores"].values():
            self.assertGreaterEqual(x["test_periods_1_3"], 6)
            self.assertGreaterEqual(x["test_periods_4_12"], 6)
        for band in ("months_1_3", "months_4_12"):
            best = min(sel["scores"], key=lambda m: sel["scores"][m][band])
            self.assertEqual(sel["scores"][sel["chosen"][band]][band], sel["scores"][best][band])
        months = self.fc["monthly_forecast"]
        self.assertEqual({m["revenue"]["method"] for m in months[:3]}, {sel["chosen"]["months_1_3"]})
        self.assertEqual({m["revenue"]["method"] for m in months[3:]}, {sel["chosen"]["months_4_12"]})

    # ---- 7. executive summary
    def test_executive_summary_holds_only_evidence_based_figures(self) -> None:
        summary = self.report.split("## 2. Financial performance")[0]
        assumed = CFOReportingAgent._assumed_figures(self.st, self.ctx.sym)
        self.assertTrue(assumed)
        self.assertFalse([x for x in assumed if x in summary])
        self.assertIn("Savings scenario (assumption-based)", self.report)
        self.assertTrue(any(c.name == "executive summary holds only evidence-based figures" and c.passed
                            for c in self.ctx.checks))


class MethodSelectionRulesTest(unittest.TestCase):
    A = FinancialForecastingAgent

    @staticmethod
    def _scores(**wapes):
        return {m: {"months_1_3": a, "months_4_12": b, "overall": (a + b) / 2, "test_periods_1_3": 8,
                    "test_periods_4_12": 6} for m, (a, b) in wapes.items()}

    def test_months_1_3_and_4_12_are_chosen_separately(self) -> None:
        ch = self.A._choose(self._scores(linear_trend=(0.10, 0.08), invoice_receipts=(0.05, 0.12)))
        self.assertEqual(ch, {"months_1_3": "invoice_receipts", "months_4_12": "linear_trend"})

    def test_a_method_with_fewer_than_6_test_periods_is_not_chosen(self) -> None:
        sc = self._scores(linear_trend=(0.10, 0.08), invoice_receipts=(0.05, 0.05))
        sc["invoice_receipts"]["test_periods_4_12"] = 5
        self.assertEqual(self.A._choose(sc)["months_4_12"], "linear_trend")

    def test_uncertainty_when_the_top_two_differ_by_over_10_percent_or_on_break_even(self) -> None:
        sc = self._scores(a=(0.05, 0.05), b=(0.06, 0.06), c=(0.20, 0.20))
        oc = {"a": {"revenue_next_12m": 100.0, "breakeven_month": "2027-04"},
              "b": {"revenue_next_12m": 109.0, "breakeven_month": "2027-04"},
              "c": {"revenue_next_12m": 50.0, "breakeven_month": None}}
        self.assertFalse(self.A._uncertainty(oc, sc)["flag"])          # 9% apart, same break-even; c is 3rd
        oc["b"]["revenue_next_12m"] = 111.0
        self.assertTrue(self.A._uncertainty(oc, sc)["flag"])           # 11% apart
        oc["b"].update(revenue_next_12m=101.0, breakeven_month=None)
        u = self.A._uncertainty(oc, sc)
        self.assertTrue(u["flag"])                                     # break-even disagrees
        self.assertEqual(u["top_two"], ["a", "b"])

    def test_confidence_is_at_most_medium_when_the_uncertainty_warning_fires(self) -> None:
        self.assertEqual(self.A._confidence(24, 0.05)["level"], "high")
        c = self.A._confidence(24, 0.05, uncertain=True)
        self.assertEqual((c["level"], c["capped_by_uncertainty"]), ("medium", True))
        self.assertEqual(self.A._confidence(3, 0.05, uncertain=True)["level"], "low")    # never raised

    def test_break_even_plan_is_a_target_not_a_measured_impact(self) -> None:
        from vcfo.agents.strategy import FinancialStrategyAgent
        recs = [{"priority": "high", "title": "Set a break-even plan", "rationale": "x", "impact_amount": 1200.0,
                 "impact_kind": "target: annual cash gap to close", "evidence": "target",
                 "confidence_key": "break_even", "linked_risks": ["Operating losses"]}]
        FinancialStrategyAgent._score(recs, [{"risk": "Operating losses", "severity": "high"}], 100.0, "₹")
        r = recs[0]
        self.assertEqual((r["evidence_impact"], r["score"], r["target_amount"], r["assumed_impact"]),
                         (0.0, 0.0, 1200.0, None))
        r["rank"] = 1
        table = "\n".join(FinancialStrategyAgent.render_ranking(recs, "₹"))
        self.assertIn("(target, not a measured impact)", table)

    def test_no_path_to_profitability_needs_most_methods(self) -> None:
        oc = {m: {"breakeven_month": be} for m, be in (("a", None), ("b", None), ("c", "2027-05"), ("d", "2027-06"))}
        self.assertFalse(self.A._no_path_majority(oc)["majority"])     # 2 of 4 is not most
        oc["c"]["breakeven_month"] = None
        self.assertTrue(self.A._no_path_majority(oc)["majority"])

    def test_no_path_risk_is_not_raised_on_a_minority(self) -> None:
        ctx = SimpleNamespace(sym="₹", config=SimpleNamespace(forecast_horizon=12), full_months=range(24))
        f = np.full(12, 100.0)
        rf = {"forecast": f, "sigma": 1.0}
        ef = {"forecast": f + 10}
        scen = {"base": {"breakeven_month": None, "total_operating_profit": -120.0, "cash_negative_month": None},
                "downside": {"cash_negative_month": None}}
        mc = {"prob_negative_by_month": np.zeros(12)}
        sel = {"no_path_to_profitability": {"methods": 6, "without_breakeven": 2, "majority": False},
               "uncertainty": {"flag": False}}
        names = [r["risk"] for r in self.A()._risks(ctx, rf, ef, scen, mc, 100.0, 100.0, sel)]
        self.assertNotIn("No path to profitability in horizon", names)
        sel["no_path_to_profitability"].update(without_breakeven=5, majority=True)
        names = [r["risk"] for r in self.A()._risks(ctx, rf, ef, scen, mc, 100.0, 100.0, sel)]
        self.assertIn("No path to profitability in horizon", names)


class SeasonalBacktestTest(unittest.TestCase):
    @staticmethod
    def _series(n: int) -> np.ndarray:
        k = np.arange(n)
        return 1000 + 5 * k + 300 * np.sin(2 * np.pi * k / 12)

    def test_seasonal_model_is_scored_and_wins_on_a_seasonal_series(self) -> None:
        r = forecast_series(self._series(24), 12, 1)
        self.assertIn("seasonal_holt", r["all_scores"])
        self.assertIn(r["model"], ("seasonal_holt", "seasonal_naive"))

    def test_no_seasonal_models_below_24_months(self) -> None:
        r = forecast_series(self._series(23), 12, 1)
        self.assertNotIn("seasonal_holt", r["all_scores"])
        self.assertFalse(r["seasonal_candidates"])


if __name__ == "__main__":
    unittest.main()
