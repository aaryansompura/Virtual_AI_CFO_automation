"""Agent 3 - Financial Forecasting: revenue, expenses, profitability, cash flow, risks (JSON output)."""
from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..classification import OPERATING_REVENUE, OPEX
from ..forecasting_models import Z80, forecast_series
from ..utils import fmt_money, fmt_pct, r2, safe_div, write_json
from .base import Agent, Check, PipelineContext


class FinancialForecastingAgent(Agent):
    key = "forecast"
    name = "Financial Forecasting"
    output_file = "forecasts/financial_forecast.json"
    requires = ("financial_summary", "cash_flow")

    def analyze(self, ctx: PipelineContext) -> dict[str, Any]:
        cfg = ctx.config
        tx = ctx.transactions
        full = ctx.full_months
        h = cfg.forecast_horizon
        if len(full) == 0:
            full = ctx.months
        rev_hist = tx[tx["flow"] == OPERATING_REVENUE].groupby("month")["amount"].sum().reindex(full, fill_value=0.0)
        exp_hist = (-tx[tx["flow"] == OPEX].groupby("month")["amount"].sum()).reindex(full, fill_value=0.0)
        start_month = full[0].month

        rf = forecast_series(rev_hist.to_numpy(), h, start_month)
        ef = forecast_series(exp_hist.to_numpy(), h, start_month)

        last = ctx.months[-1]
        fmonths = [str(last + i) for i in range(1, h + 1)]
        cash0 = float(ctx.results["cash_flow"]["current_cash"])

        profit = rf["forecast"] - ef["forecast"]
        cash_path = cash0 + np.cumsum(profit)
        # scenario paths use the 80% bounds (downside: low revenue + high costs)
        down_profit = rf["lower80"] - ef["upper80"]
        up_profit = rf["upper80"] - ef["lower80"]
        down_cash = cash0 + np.cumsum(down_profit)
        up_cash = cash0 + np.cumsum(up_profit)

        mc = self._monte_carlo(rf, ef, cash0, h, cfg.monte_carlo_paths, cfg.random_seed)

        monthly = []
        for i, m in enumerate(fmonths):
            monthly.append({
                "month": m,
                "revenue": {"forecast": r2(rf["forecast"][i]), "lower_80": r2(rf["lower80"][i]),
                            "upper_80": r2(rf["upper80"][i])},
                "expenses": {"forecast": r2(ef["forecast"][i]), "lower_80": r2(ef["lower80"][i]),
                             "upper_80": r2(ef["upper80"][i])},
                "operating_profit": r2(profit[i]),
                "operating_margin": r2(safe_div(profit[i], rf["forecast"][i]), 4),
                "operating_cash_flow": r2(profit[i]),
                "cash_balance": {"base": r2(cash_path[i]), "downside": r2(down_cash[i]), "upside": r2(up_cash[i]),
                                 "p10": r2(mc["cash_p10"][i]), "p50": r2(mc["cash_p50"][i]),
                                 "p90": r2(mc["cash_p90"][i])},
                "probability_cash_negative": r2(mc["prob_negative_by_month"][i], 4),
            })

        def first(cond_arr) -> str | None:
            idx = np.flatnonzero(cond_arr)
            return fmonths[idx[0]] if len(idx) else None

        scenarios = {}
        for name, p, c in [("base", profit, cash_path), ("downside", down_profit, down_cash),
                           ("upside", up_profit, up_cash)]:
            scenarios[name] = {"total_revenue": r2(float((rf["forecast"] if name == "base" else
                                                          rf["lower80"] if name == "downside" else rf["upper80"]).sum())),
                               "total_operating_profit": r2(float(p.sum())), "ending_cash": r2(float(c[-1])),
                               "cash_negative_month": first(c < 0), "breakeven_month": first(p >= 0)}

        hist_rev_avg = float(rev_hist[-3:].mean()) if len(rev_hist) else 0.0
        fc_rev_avg = float(rf["forecast"][:3].mean())
        risks = self._risks(ctx, rf, ef, scenarios, mc, hist_rev_avg, fc_rev_avg)

        return {
            "metadata": {
                "company": cfg.company_name,
                "generated_on": _dt.date.today().isoformat(),
                "currency_symbol": cfg.currency_symbol,
                "last_actual_month": str(last),
                "horizon_months": h,
                "training_months": [str(m) for m in full],
                "starting_cash": r2(cash0),
                "basis": "cash basis; operating cash flow = forecast revenue - forecast operating expenses; "
                         "no new financing, capex or debt service assumed",
            },
            "methodology": {
                "model_selection": "Each series is forecast by the candidate with the lowest WAPE on a holdout of the "
                                   "last months (moving average, linear trend, damped Holt, seasonal Holt if 24+ "
                                   "months). The winner is refitted on all full months.",
                "revenue_model": {"model": rf["model"], "backtest_wape": r2(rf["backtest_wape"], 4),
                                  "candidate_scores": {k: r2(v, 4) for k, v in rf["all_scores"].items()},
                                  "holdout_months": rf["holdout_months"], "residual_sigma": r2(rf["sigma"])},
                "expense_model": {"model": ef["model"], "backtest_wape": r2(ef["backtest_wape"], 4),
                                  "candidate_scores": {k: r2(v, 4) for k, v in ef["all_scores"].items()},
                                  "holdout_months": ef["holdout_months"], "residual_sigma": r2(ef["sigma"])},
                "intervals": f"80% interval = forecast +/- {Z80} x sigma x sqrt(months ahead); sigma = larger of "
                             "in-sample RMSE and holdout error.",
                "monte_carlo": f"{cfg.monte_carlo_paths} simulated paths (seed {cfg.random_seed}); revenue and "
                               "expense levels follow independent random walks around the forecast with the "
                               "model sigma; cash = starting cash + cumulative simulated profit.",
                "confidence": self._confidence(len(full), rf["backtest_wape"]),
            },
            "summary": {
                "revenue_next_12m": r2(float(rf["forecast"][:12].sum())),
                "expenses_next_12m": r2(float(ef["forecast"][:12].sum())),
                "operating_profit_next_12m": r2(float(profit[:12].sum())),
                "avg_monthly_revenue_growth": r2(safe_div(rf["forecast"][-1] - rf["forecast"][0],
                                                          abs(rf["forecast"][0]) * max(h - 1, 1)), 4),
                "revenue_run_rate_change": r2(safe_div(fc_rev_avg - hist_rev_avg, abs(hist_rev_avg)), 4),
                "ending_cash_base": r2(float(cash_path[-1])),
                "breakeven_month_base": scenarios["base"]["breakeven_month"],
                "cash_negative_month_base": scenarios["base"]["cash_negative_month"],
                "probability_cash_negative_within_horizon": r2(mc["prob_negative_by_month"][-1], 4),
                "median_cash_out_month": mc["median_cash_out_month_index"] and fmonths[mc["median_cash_out_month_index"] - 1],
                "probability_profitable_final_month": r2(mc["prob_profitable_final"], 4),
            },
            "monthly_forecast": monthly,
            "scenarios": scenarios,
            "expense_run_rate_by_category": self._category_run_rate(ctx),
            "risks": risks,
            "history": {"revenue": {str(k): r2(v) for k, v in rev_hist.items()},
                        "expenses": {str(k): r2(v) for k, v in exp_hist.items()}},
        }

    @staticmethod
    def _monte_carlo(rf, ef, cash0, h, n, seed) -> dict:
        rng = np.random.default_rng(seed)
        rev_dev = np.cumsum(rng.normal(0, rf["sigma"] or 0.0, (n, h)), axis=1)
        exp_dev = np.cumsum(rng.normal(0, ef["sigma"] or 0.0, (n, h)), axis=1)
        rev = np.maximum(rf["forecast"] + rev_dev, 0)
        exp = np.maximum(ef["forecast"] + exp_dev, 0)
        cash = cash0 + np.cumsum(rev - exp, axis=1)
        went_negative = np.minimum.accumulate(cash, axis=1) < 0
        # month index (1-based) at which each path first goes negative; h + 1 = never within horizon
        first_neg = np.where(went_negative.any(axis=1), went_negative.argmax(axis=1) + 1, h + 1)
        median_out = int(np.median(first_neg))
        return {
            "cash_p10": np.percentile(cash, 10, axis=0), "cash_p50": np.percentile(cash, 50, axis=0),
            "cash_p90": np.percentile(cash, 90, axis=0),
            "prob_negative_by_month": went_negative.mean(axis=0),
            # only meaningful when more than half of the paths run out of cash inside the horizon
            "median_cash_out_month_index": median_out if median_out <= h else None,
            "prob_profitable_final": float(((rev - exp)[:, -1] >= 0).mean()),
        }

    @staticmethod
    def _confidence(n_months: int, wape) -> dict:
        if n_months < 6:
            level = "low"
        elif wape is None or wape > 0.25:
            level = "low" if n_months < 12 else "medium"
        elif wape > 0.10:
            level = "medium"
        else:
            level = "high" if n_months >= 12 else "medium"
        return {"level": level, "history_months": n_months, "revenue_backtest_wape": r2(wape, 4),
                "rule": "high: 12+ months and holdout WAPE <= 10%; medium: WAPE <= 25% or 12+ months; else low"}

    def _category_run_rate(self, ctx: PipelineContext) -> list[dict]:
        cats = ctx.results["financial_summary"]["expense_categories"]
        out = []
        for c in cats:
            rr = c["recent_3m_avg"] if c["recent_3m_avg"] is not None else c["avg_monthly"]
            out.append({"category": c["category"], "monthly_run_rate": r2(rr),
                        "annualised": r2((rr or 0) * 12),
                        "method": "average of the last 3 full months, held flat"})
        return out

    def _risks(self, ctx, rf, ef, scen, mc, hist_rev_avg, fc_rev_avg) -> list[dict]:
        s = ctx.sym
        risks = []
        p_neg = float(mc["prob_negative_by_month"][-1])
        if p_neg > 0.05:
            risks.append({"risk": "Cash depletion", "severity": "critical" if p_neg > 0.5 else "high" if p_neg > 0.2
                          else "medium", "metric": {"probability_cash_negative": r2(p_neg, 4)},
                          "explanation": f"{p_neg:.0%} of simulated paths run out of cash within "
                                         f"{ctx.config.forecast_horizon} months."})
        if scen["base"]["cash_negative_month"]:
            risks.append({"risk": "Base-case cash-out", "severity": "critical",
                          "metric": {"month": scen["base"]["cash_negative_month"]},
                          "explanation": "Even the central forecast runs out of cash before the horizon ends."})
        elif scen["downside"]["cash_negative_month"]:
            risks.append({"risk": "Downside cash-out", "severity": "high",
                          "metric": {"month": scen["downside"]["cash_negative_month"]},
                          "explanation": "If revenue lands at the low end and costs at the high end of the 80% "
                                         "range, cash runs out within the horizon."})
        if scen["base"]["breakeven_month"] is None and scen["base"]["total_operating_profit"] < 0:
            risks.append({"risk": "No path to profitability in horizon", "severity": "high",
                          "metric": {"forecast_operating_profit": scen["base"]["total_operating_profit"]},
                          "explanation": "The base forecast never reaches a profitable month; the business "
                                         "depends on new financing or cost changes."})
        rev_growth = safe_div(rf["forecast"][-1] - rf["forecast"][0], abs(rf["forecast"][0]))
        exp_growth = safe_div(ef["forecast"][-1] - ef["forecast"][0], abs(ef["forecast"][0]))
        if rev_growth is not None and exp_growth is not None and exp_growth > rev_growth + 0.05:
            risks.append({"risk": "Costs outgrowing revenue", "severity": "medium",
                          "metric": {"forecast_revenue_growth": r2(rev_growth, 4),
                                     "forecast_expense_growth": r2(exp_growth, 4)},
                          "explanation": f"Forecast expenses grow {fmt_pct(exp_growth)} over the horizon vs "
                                         f"{fmt_pct(rev_growth)} for revenue, compressing margins."})
        if rev_growth is not None and rev_growth < -0.05:
            risks.append({"risk": "Declining revenue", "severity": "high",
                          "metric": {"forecast_revenue_growth": r2(rev_growth, 4)},
                          "explanation": "The selected revenue model projects a decline over the horizon."})
        rel_sigma = safe_div(rf["sigma"], abs(hist_rev_avg))
        if rel_sigma is not None and rel_sigma > 0.2:
            risks.append({"risk": "High revenue uncertainty", "severity": "medium",
                          "metric": {"revenue_sigma_vs_recent_avg": r2(rel_sigma, 4)},
                          "explanation": f"Monthly revenue error is about {fmt_pct(rel_sigma, 0)} of recent "
                                         "revenue, so plan around the downside scenario."})
        if len(ctx.full_months) < 6:
            risks.append({"risk": "Short history", "severity": "medium",
                          "metric": {"full_months": len(ctx.full_months)},
                          "explanation": "Fewer than 6 full months of data; forecasts are indicative only."})
        return risks

    def verify(self, d: dict, ctx: PipelineContext) -> list[Check]:
        mf = d["monthly_forecast"]
        h = ctx.config.forecast_horizon
        profit_ok = all(abs(m["revenue"]["forecast"] - m["expenses"]["forecast"] - m["operating_profit"]) < 0.05 for m in mf)
        bounds_ok = all(m["revenue"]["lower_80"] <= m["revenue"]["forecast"] + 0.01 <= m["revenue"]["upper_80"] + 0.02
                        and m["expenses"]["lower_80"] <= m["expenses"]["forecast"] + 0.01 <= m["expenses"]["upper_80"] + 0.02
                        for m in mf)
        cash = d["metadata"]["starting_cash"]
        cash_ok = True
        for m in mf:
            cash += m["operating_cash_flow"]
            cash_ok &= abs(cash - m["cash_balance"]["base"]) < 1.0
        probs = [m["probability_cash_negative"] for m in mf]
        return [
            self.check_true("forecast covers the full horizon", len(mf) == h, f"{len(mf)} of {h} months"),
            self.check_true("operating profit = operating revenue - operating expenses each month", profit_ok),
            self.check_true("forecast lies inside its 80% interval", bounds_ok),
            self.check_true("cash path = starting cash + cumulative cash flow", cash_ok),
            self.check_true("cash-out probability is monotonic and within [0,1]",
                            all(0 <= p <= 1 for p in probs) and all(b >= a - 1e-9 for a, b in zip(probs, probs[1:]))),
            self.check_true("no negative revenue/expense forecasts",
                            all(m["revenue"]["forecast"] >= 0 and m["expenses"]["forecast"] >= 0 for m in mf)),
        ]

    def write(self, path: Path, data: dict, ctx: PipelineContext) -> None:
        write_json(path, data)
