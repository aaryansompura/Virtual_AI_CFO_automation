"""Agent 3 - Financial Forecasting: revenue, expenses, profitability, cash flow, risks (JSON output)."""
from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..classification import FINANCING, OPERATING_REVENUE, OPEX
from ..forecasting_models import Z80, forecast_series, model_forecast, model_names
from ..utils import fmt_money, fmt_pct, month_label, r2, safe_div, write_json
from .base import Agent, Check, PipelineContext


PLAN_METHOD = "commitments_then_trend" # dated commitments first, then the trend (vcfo/cash_commitments.py)
INVOICE_METHOD = "invoice_receipts"   # receipts from issued invoices + new invoicing + revenue with no invoice
ROLLING_MIN_TRAIN = 13                # months of history before a rolling origin (seasonal models need 13)
ROLLING_MIN_PERIODS = 6               # rolling test periods needed in each horizon band
UNCERTAINTY_REVENUE_GAP = 0.10        # top two methods further apart than this on 12-month revenue = uncertain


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

        ef = forecast_series(exp_hist.to_numpy(), h, start_month)

        last = ctx.months[-1]
        fmonths = [str(last + i) for i in range(1, h + 1)]
        cash0 = float(ctx.results["cash_flow"]["current_cash"])
        floor = float(ctx.results["cash_flow"]["funding"]["floor"])      # 0, or -(overdraft limit)
        commitments = self._commitments(ctx, full, fmonths)
        fin = np.array([x["total"] for x in commitments["by_month"]])
        # revenue: every method scored on a rolling-origin backtest; the best for months 1-3 and for months
        # 4-12 are chosen separately. Receipts from invoices already issued are always reported as their own line.
        recv = (ctx.documents or {}).get("receivables")
        sel = self._select_revenue(recv, rev_hist, full, h, fmonths, start_month, ef, cash0)
        rf, selection, receipts = sel["rf"], sel["selection"], sel["receipts"]
        ch = selection["chosen"]
        # with dated commitments on file, cash is built from them first and the trend is added on top
        plan = self._plan_paths((ctx.documents or {}).get("cash_plan"), rf, ef, h)
        if plan:
            rf, ef, fin, selection = plan["rf"], plan["ef"], plan["fin"], None
            ch = {"months_1_3": PLAN_METHOD, "months_4_12": PLAN_METHOD}
            for i, row in enumerate(commitments["by_month"]):
                row["total"] = r2(fin[i])
            commitments["next_12m"] = r2(float(fin[:12].sum()))

        profit = rf["forecast"] - ef["forecast"]
        cash_path = cash0 + np.cumsum(profit - fin)
        # scenario paths use the 80% bounds (downside: low revenue + high costs)
        # (with a cash plan only its trend part: a late commitment moves between months, it is not lost)
        down_rev, up_rev = rf.get("low_path", rf["lower80"]), rf.get("high_path", rf["upper80"])
        down_profit = down_rev - ef.get("high_path", ef["upper80"])
        up_profit = up_rev - ef.get("low_path", ef["lower80"])
        down_cash = cash0 + np.cumsum(down_profit - fin)
        up_cash = cash0 + np.cumsum(up_profit - fin)

        if plan:
            mc = self._monte_carlo_plan(plan, rf, ef, fin, cash0, cfg.monte_carlo_paths, cfg.random_seed, floor)
            cash_plan = self._plan_output(plan, ctx.documents["cash_plan"], cash0, floor, fmonths, cfg)
        else:
            mc = self._monte_carlo(rf, ef, cash0, h, cfg.monte_carlo_paths, cfg.random_seed, fin, floor)
            cash_plan = None

        monthly = []
        for i, m in enumerate(fmonths):
            monthly.append({
                "month": m,
                "revenue": {"forecast": r2(rf["forecast"][i]), "lower_80": r2(rf["lower80"][i]),
                            "upper_80": r2(rf["upper80"][i]),
                            "method": ch["months_1_3" if i < 3 else "months_4_12"] or rf["model"],
                            **({"expected_from_open_invoices": r2(receipts["known"][i])} if receipts else {}),
                            **({"from_new_invoices": r2(receipts["new"][i]),
                                "no_invoice": r2(receipts["no_invoice"][i])}
                               if receipts and ch["months_1_3" if i < 3 else "months_4_12"] == INVOICE_METHOD
                               else {})},
                "expenses": {"forecast": r2(ef["forecast"][i]), "lower_80": r2(ef["lower80"][i]),
                             "upper_80": r2(ef["upper80"][i])},
                "operating_profit": r2(profit[i]),
                "operating_margin": r2(safe_div(profit[i], rf["forecast"][i]), 4),
                "operating_cash_flow": r2(profit[i]),
                "financing_payments": r2(fin[i]),
                "cash_balance": {"base": r2(cash_path[i]), "downside": r2(down_cash[i]), "upside": r2(up_cash[i]),
                                 "p10": r2(mc["cash_p10"][i]), "p50": r2(mc["cash_p50"][i]),
                                 "p90": r2(mc["cash_p90"][i])},
                "probability_cash_negative": r2(mc["prob_negative_by_month"][i], 4),
                **({"plan": cash_plan["by_month"][i]} if cash_plan else {}),
            })

        def first(cond_arr) -> str | None:
            idx = np.flatnonzero(cond_arr)
            return fmonths[idx[0]] if len(idx) else None

        scenarios = {}
        for name, p, c in [("base", profit, cash_path), ("downside", down_profit, down_cash),
                           ("upside", up_profit, up_cash)]:
            scenarios[name] = {"total_revenue": r2(float((rf["forecast"] if name == "base" else
                                                          down_rev if name == "downside" else up_rev).sum())),
                               "total_operating_profit": r2(float(p.sum())), "ending_cash": r2(float(c[-1])),
                               "cash_negative_month": first(c < floor), "breakeven_month": first(p >= 0)}

        hist_rev_avg = float(rev_hist[-3:].mean()) if len(rev_hist) else 0.0
        fc_rev_avg = float(rf["forecast"][:3].mean())
        risks = self._risks(ctx, rf, ef, scenarios, mc, hist_rev_avg, fc_rev_avg, selection)

        return {
            "metadata": {
                "company": cfg.company_name,
                "generated_on": _dt.date.today().isoformat(),
                "currency_symbol": cfg.currency_symbol,
                "last_actual_month": str(last),
                "horizon_months": h,
                "training_months": [str(m) for m in full],
                "starting_cash": r2(cash0),
                "basis": (f"cash basis, including {ctx.tax_name}: known commitments first, then the trend of new business; "
                          "revenue = money received from sales, expenses = operating payments including the tax paid over, "
                          "less loan instalments and recurring financing payments; no new financing or capex "
                          "assumed") if plan else f"cash basis{ctx.incl}; operating cash flow = forecast revenue - forecast operating expenses"
                         + (", less scheduled loan instalments and recurring financing payments; no new "
                            "financing or capex assumed" if fin.any() else
                            "; no new financing, capex or debt service assumed"),
                "cash_floor": r2(floor),
                "cash_floor_meaning": ("the overdraft limit: 'negative' below means beyond the limit" if floor else
                                       "zero: no overdraft limit is set in company_profile.json"),
            },
            "financing_commitments": commitments,
            "cash_plan": cash_plan,
            "methodology": {
                "model_selection": ("Cash plan: " + ctx.documents["cash_plan"]["rule"] + ". Each trend uses the candidate (average, "
                                    "damped trend, last year x growth) with the lowest rolling backtest error."
                                    ) if plan else "Revenue: every method (moving average, linear trend, damped Holt; seasonal Holt "
                                   "and seasonal naive with 24+ months of history"
                                   + ("; invoice receipts = receipts from invoices already issued at each customer's "
                                      "median days-to-pay + new invoicing collected by the historical month-lag "
                                      "profile + revenue with no invoice" if receipts else "")
                                   + ") is scored on a rolling-origin backtest and the lowest WAPE is chosen "
                                   "separately for months 1-3 and months 4-12. Expenses: the candidate with the "
                                   "lowest WAPE on a holdout of the last months, refitted on all full months.",
                "revenue_model": {"model": rf["model"], "backtest_wape": r2(rf["backtest_wape"], 4),
                                  "candidate_scores": {k: r2(v, 4) for k, v in rf["all_scores"].items()},
                                  "rolling_test_origins": rf["holdout_months"], "residual_sigma": r2(rf["sigma"])},
                **({"revenue_selection": selection} if selection else {}),
                "expense_model": {"model": ef["model"], "backtest_wape": r2(ef["backtest_wape"], 4),
                                  "candidate_scores": {k: r2(v, 4) for k, v in ef["all_scores"].items()},
                                  "holdout_months": ef["holdout_months"], "residual_sigma": r2(ef["sigma"])},
                "intervals": f"80% interval = forecast +/- {Z80} x the plan's own backtest error for months 1-3 and 4-12."
                             if plan else f"80% interval = forecast +/- {Z80} x sigma x sqrt(months ahead); revenue sigma = the "
                             "chosen method's one-month-ahead rolling RMSE (per horizon band); expense sigma = larger "
                             "of in-sample RMSE and holdout error.",
                "monte_carlo": f"{cfg.monte_carlo_paths} simulated paths (seed {cfg.random_seed}); the trend part varies by "
                               "its backtest error, carried from month to month as in the backtest; a commitment can only "
                               "slip into the next month." if plan else f"{cfg.monte_carlo_paths} simulated paths (seed {cfg.random_seed}); revenue and "
                               "expense levels follow independent random walks around the forecast with the "
                               "model sigma; cash = starting cash + cumulative simulated profit"
                               + (" - loan and owner payments" if fin.any() else "") + ".",
                "confidence": self._confidence(len(full), rf["backtest_wape"], bool(selection and selection["uncertainty"]["flag"])),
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
            "receipts_from_issued_invoices": receipts["summary"] if receipts else None,
            "scenarios": scenarios,
            "expense_run_rate_by_category": self._category_run_rate(ctx),
            "risks": risks,
            "history": {"revenue": {str(k): r2(v) for k, v in rev_hist.items()},
                        "expenses": {str(k): r2(v) for k, v in exp_hist.items()}},
        }

    # ------------------------------------------------------------------ cash plan: commitments, then trend
    @staticmethod
    def _plan_paths(plan: dict | None, rf: dict, ef: dict, h: int) -> dict | None:
        if not plan:
            return None

        def total(layers, direction, section="operating", kind=None) -> np.ndarray:
            return sum((np.array(x["amounts"]) for x in layers if x["direction"] == direction
                        and x["section"] == section and (kind is None or x["kind"] == kind)), np.zeros(h))

        base, usual, test = plan["layers"], plan["layers_usual_timing"], plan["backtest"]
        fin = total(base, "out", "financing")
        carry = test["error_carry_over"] if test else 0.0
        out: dict[str, Any] = {"fin": fin, "carry": carry}
        # a scenario is a bad (or good) year, not 12 bad months in a row: the monthly error is scaled down to what
        # it is worth on the total, given how far one month's error carries into the next
        gap = np.abs(np.subtract.outer(np.arange(h), np.arange(h)))
        year = float(np.sqrt((carry ** gap).sum())) / h
        for key, side, old in (("rf", "in", rf), ("ef", "out", ef)):
            fc, tr = total(base, side), total(base, side, kind="trend")
            rm = test["rmse"] if test else {}
            near = rm.get(f"{side}_near", old["sigma"])
            sd = np.array([near if i < 3 else rm.get(f"{side}_far", near) for i in range(h)])
            share = np.divide(tr, fc, out=np.zeros(h), where=fc > 0)
            trend_sd, slip_sd = sd * share, sd * (1 - share)
            w = test["wape"] if test else {}
            out[key] = {"model": PLAN_METHOD, "forecast": fc, "lower80": np.maximum(fc - Z80 * sd, 0),
                        "upper80": fc + Z80 * sd, "low_path": np.maximum(fc - Z80 * trend_sd * year, 0),
                        "high_path": fc + Z80 * trend_sd * year, "sigma": float(sd.max()), "trend_sd": trend_sd,
                        "slip_sd": slip_sd, "backtest_wape": w.get(f"plan_{side}_overall"),
                        "all_scores": {PLAN_METHOD: w.get(f"plan_{side}_overall"),
                                       "trend only": w.get(f"trend_{side}_overall")},
                        "holdout_months": len(test["origins"]) if test else 0}
        out["usual"] = {"in": total(usual, "in"), "out": total(usual, "out"),
                        "fin": total(usual, "out", "financing")} if usual else None
        out["parts"] = {f"{k}_{d}": total(base, d, kind=k) for k in ("commitment", "trend") for d in ("in", "out")}
        return out

    @staticmethod
    def _monte_carlo_plan(plan, rf, ef, fin, cash0, n, seed, floor) -> dict:
        """Trend errors carry over from month to month; a commitment error is a payment that slips into the next
        month, so it moves cash between two months and never creates or destroys any."""
        rng = np.random.default_rng(seed)
        h, phi = len(fin), plan["carry"]

        def draw(x: dict) -> np.ndarray:
            z = rng.normal(size=(n, h))
            for i in range(1, h):
                z[:, i] = phi * z[:, i - 1] + np.sqrt(1 - phi ** 2) * z[:, i]
            slip = np.abs(rng.normal(size=(n, h))) * x["slip_sd"]
            slip = np.minimum(slip, x["forecast"])
            return np.maximum(x["forecast"] + z * x["trend_sd"] - slip + np.pad(slip, ((0, 0), (1, 0)))[:, :-1], 0)

        def paths(inn: dict, out: dict, f) -> tuple[np.ndarray, np.ndarray]:
            rev, exp = draw(inn), draw(out)
            return rev - exp, cash0 + np.cumsum(rev - exp - f, axis=1)

        profit, cash = paths(rf, ef, fin)
        gone = np.minimum.accumulate(cash, axis=1) < floor
        first = np.where(gone.any(axis=1), gone.argmax(axis=1) + 1, h + 1)
        median_out = int(np.median(first))
        usual = None
        if plan["usual"]:
            u = plan["usual"]
            _, c2 = paths({**rf, "forecast": u["in"]}, {**ef, "forecast": u["out"]}, u["fin"])
            usual = float((np.minimum.accumulate(c2, axis=1) < floor)[:, -1].mean())
        plan["p_usual"] = usual
        return {"cash_p10": np.percentile(cash, 10, axis=0), "cash_p50": np.percentile(cash, 50, axis=0),
                "cash_p90": np.percentile(cash, 90, axis=0), "prob_negative_by_month": gone.mean(axis=0),
                "median_cash_out_month_index": median_out if median_out <= h else None,
                "prob_profitable_final": float((profit[:, -1] >= 0).mean())}

    @staticmethod
    def _plan_output(plan, src: dict, cash0: float, floor: float, fmonths: list[str], cfg) -> dict:
        p, fin = plan["parts"], plan["fin"]
        base = cash0 + np.cumsum(plan["rf"]["forecast"] - plan["ef"]["forecast"] - fin)
        u = plan["usual"]
        usual = cash0 + np.cumsum(u["in"] - u["out"] - u["fin"]) if u else None

        def low(path) -> dict:
            i = int(np.argmin(path))
            return {"month": fmonths[i], "cash": r2(float(path[i])), "beyond_limit": r2(max(floor - float(path[i]), 0.0)),
                    "months_beyond_limit": [m for m, v in zip(fmonths, path) if v < floor]}

        return {
            "tax_basis": src["tax_basis"], "rule": src["rule"], "layers": src["layers"],
            "layers_usual_timing": src["layers_usual_timing"], "facts": src["facts"], "backtest": src["backtest"],
            "by_month": [{"committed_in": r2(p["commitment_in"][i]), "committed_out": r2(p["commitment_out"][i]),
                          "trend_in": r2(p["trend_in"][i]), "trend_out": r2(p["trend_out"][i]),
                          "financing": r2(fin[i]), "closing_cash": r2(float(base[i])),
                          "closing_cash_usual_supplier_delay": r2(float(usual[i])) if u else None}
                         for i in range(len(fmonths))],
            "lowest_if_bills_paid_when_due": low(base),
            "lowest_at_usual_supplier_delay": low(usual) if u else None,
            "ending_cash_usual_supplier_delay": r2(float(usual[-1])) if u else None,
            "probability_beyond_limit_usual_supplier_delay": r2(plan["p_usual"], 4),
        }

    # ------------------------------------------------------------------ revenue: rolling-origin method choice
    @staticmethod
    def _composite(doc_y: np.ndarray, und_y: np.ndarray, schedule: dict, months: list[str],
                   start_month: int) -> dict:
        """Cash revenue built bottom-up: receipts expected from invoices already issued (schedule) + new invoicing
        forecast by its own model and collected by the historical month-lag profile + revenue with no invoice
        forecast by its own model."""
        h = len(months)
        inv = forecast_series(doc_y, h, start_month)
        und = forecast_series(und_y, h, start_month)
        lag = schedule["lag_profile"]
        known = np.array([schedule["expected_by_month"].get(m, 0.0) for m in months])
        new = np.array([sum(inv["forecast"][j] * lag[i - j] for j in range(i + 1) if i - j < len(lag))
                        for i in range(h)])
        return {"forecast": np.maximum(known + new + und["forecast"], 0), "known": known, "new": new,
                "no_invoice": und["forecast"], "new_invoicing_model": inv["model"], "no_invoice_model": und["model"]}

    def _method_paths(self, y: np.ndarray, doc_y, und_y, schedule: dict | None, months: list[str],
                      start_month: int, n_history: int) -> dict[str, np.ndarray | None]:
        """Every revenue method's forecast from history y (the cash-trend models fitted directly to cash revenue,
        and the invoice-receipts method when a receipts schedule exists)."""
        h = len(months)
        out: dict[str, Any] = {m: model_forecast(y, h, m, start_month) for m in model_names(n_history)}
        if schedule is not None:
            out[INVOICE_METHOD] = self._composite(doc_y, und_y, schedule, months, start_month)["forecast"]
        return out

    def _rolling_backtest(self, rev_hist: pd.Series, full, recv: dict | None, start_month: int) -> dict:
        """Rolling-origin backtest: from every month with ROLLING_MIN_TRAIN+ months behind it, each method
        forecasts up to 12 months ahead on data before that month only (the receipts schedule as it stood then).
        Errors are pooled into WAPE for months 1-3 and months 4-12 ahead; each origin is one test period."""
        y = rev_hist.to_numpy(dtype=float)
        n = len(y)
        mon = {pd.Period(m["month"], freq="M"): m for m in recv["monthly"]} if recv else {}
        doc = np.array([mon[m]["documented_accrual"] if m in mon else 0.0 for m in full])
        und = np.array([mon[m]["accrual"] - mon[m]["documented_accrual"] if m in mon else 0.0 for m in full])
        schedules = (recv or {}).get("receipts_backtests") or {}
        acc: dict[str, dict[str, list]] = {}
        origins = []
        for o in range(ROLLING_MIN_TRAIN, n):
            key = str(full[o])
            sched = schedules.get(key) if recv else None
            if recv and sched is None:
                continue                      # keep every method on the same test periods
            ahead = [str(full[o] + k) for k in range(min(12, n - o))]
            paths = self._method_paths(y[:o], doc[:o], und[:o], sched, ahead, start_month, n)
            origins.append(key)
            for m, p in paths.items():
                if p is None:
                    continue
                a = acc.setdefault(m, {"near_err": [], "near_act": [], "far_err": [], "far_act": [], "h1": [],
                                       "near_periods": 0, "far_periods": 0})
                a["near_periods"] += 1
                a["far_periods"] += int(len(ahead) >= 4)
                for k in range(len(ahead)):
                    err, act = p[k] - y[o + k], y[o + k]
                    band = "near" if k < 3 else "far"
                    a[f"{band}_err"].append(abs(err))
                    a[f"{band}_act"].append(abs(act))
                    if k == 0:
                        a["h1"].append(err)
        scores = {}
        for m, a in acc.items():
            near = sum(a["near_err"]) / sum(a["near_act"]) if sum(a["near_act"]) else None
            far = sum(a["far_err"]) / sum(a["far_act"]) if sum(a["far_act"]) else None
            tot_act = sum(a["near_act"]) + sum(a["far_act"])
            scores[m] = {"months_1_3": r2(near, 4), "test_periods_1_3": a["near_periods"],
                         "months_4_12": r2(far, 4), "test_periods_4_12": a["far_periods"],
                         "overall": r2((sum(a["near_err"]) + sum(a["far_err"])) / tot_act, 4) if tot_act else None,
                         "h1_rmse": r2(float(np.sqrt(np.mean(np.square(a["h1"])))) if a["h1"] else None),
                         "_near": (sum(a["near_err"]), sum(a["near_act"])), "_far": (sum(a["far_err"]), sum(a["far_act"]))}
        return {"origins": origins, "scores": scores}

    @staticmethod
    def _choose(scores: dict) -> dict:
        """Lowest WAPE for months 1-3 and, separately, for months 4-12 (ties: the earlier, simpler method)."""
        order = list(scores)

        def best(band: str, periods: str):
            ok = [m for m in order if scores[m][band] is not None and scores[m][periods] >= ROLLING_MIN_PERIODS]
            return min(ok, key=lambda m: (scores[m][band], order.index(m))) if ok else None
        return {"months_1_3": best("months_1_3", "test_periods_1_3"),
                "months_4_12": best("months_4_12", "test_periods_4_12")}

    @staticmethod
    def _uncertainty(outcomes: dict, scores: dict) -> dict:
        """Compare the two methods with the lowest overall rolling WAPE: forecast uncertainty when their 12-month
        revenue differs by more than UNCERTAINTY_REVENUE_GAP or their break-even months differ."""
        ranked = sorted((m for m in outcomes if scores.get(m, {}).get("overall") is not None),
                        key=lambda m: scores[m]["overall"])
        if len(ranked) < 2:
            return {"flag": False, "top_two": ranked, "reasons": []}
        a, b = (outcomes[m] for m in ranked[:2])
        gap = safe_div(abs(b["revenue_next_12m"] - a["revenue_next_12m"]), abs(a["revenue_next_12m"]))
        reasons = []
        if gap is not None and gap > UNCERTAINTY_REVENUE_GAP:
            reasons.append(f"12-month revenue differs by {gap:.0%}")
        if a["breakeven_month"] != b["breakeven_month"]:
            reasons.append(f"break-even {a['breakeven_month'] or 'not within the horizon'} vs "
                           f"{b['breakeven_month'] or 'not within the horizon'}")
        return {"flag": bool(reasons), "top_two": ranked[:2], "revenue_gap": r2(gap, 4), "reasons": reasons}

    @staticmethod
    def _no_path_majority(outcomes: dict) -> dict:
        """How many methods reach no profitable month within the horizon; 'most' = more than half."""
        none = [m for m, o in outcomes.items() if o["breakeven_month"] is None]
        return {"methods": len(outcomes), "without_breakeven": len(none), "methods_without_breakeven": none,
                "majority": len(none) * 2 > len(outcomes)}

    def _select_revenue(self, recv: dict | None, rev_hist: pd.Series, full, h: int, fmonths: list[str],
                        start_month: int, ef: dict, cash0: float) -> dict:
        y = rev_hist.to_numpy(dtype=float)
        n = len(y)
        has_receipts = bool(recv and recv.get("receipts_forecast") and recv.get("monthly"))
        mon = {pd.Period(m["month"], freq="M"): m for m in recv["monthly"]} if has_receipts else {}
        doc = np.array([mon[m]["documented_accrual"] if m in mon else 0.0 for m in full])
        und = np.array([mon[m]["accrual"] - mon[m]["documented_accrual"] if m in mon else 0.0 for m in full])
        comp = self._composite(doc, und, recv["receipts_forecast"], fmonths, start_month) if has_receipts else None
        paths = self._method_paths(y, doc, und, None, fmonths, start_month, n)
        if comp is not None:
            paths[INVOICE_METHOD] = comp["forecast"]
        paths = {m: p for m, p in paths.items() if p is not None}

        bt = self._rolling_backtest(rev_hist, full, recv if has_receipts else None, start_month)
        scores = {m: s for m, s in bt["scores"].items() if m in paths}
        chosen = self._choose(scores) if scores else {"months_1_3": None, "months_4_12": None}
        outcomes = {}
        for m, p in paths.items():
            prof = p - ef["forecast"]
            idx = np.flatnonzero(prof >= 0)
            outcomes[m] = {"revenue_next_12m": r2(float(p[:12].sum())),
                           "operating_profit_next_12m": r2(float(prof[:12].sum())),
                           "ending_cash": r2(float(cash0 + prof.sum())),
                           "breakeven_month": fmonths[idx[0]] if len(idx) else None}

        if chosen["months_1_3"] and chosen["months_4_12"]:
            m1, m2 = chosen["months_1_3"], chosen["months_4_12"]
            fc = np.concatenate([paths[m1][:3], paths[m2][3:]])
            s1, s2 = scores[m1]["h1_rmse"] or 0.0, scores[m2]["h1_rmse"] or 0.0
            sig = np.array([s1 if i < 3 else s2 for i in range(h)])
            e1, a1 = scores[m1]["_near"]
            e2, a2 = scores[m2]["_far"]
            wape_ = (e1 + e2) / (a1 + a2) if a1 + a2 else None
            model = m1 if m1 == m2 else f"{m1} (months 1-3) + {m2} (months 4-12)"
            fallback = None
        else:                                   # too few rolling test periods: the single-holdout selection
            plain = forecast_series(y, h, start_month)
            fc, sig, wape_, model = plain["forecast"], np.full(h, plain["sigma"]), plain["backtest_wape"], plain["model"]
            m1 = m2 = None
            fallback = (f"fewer than {ROLLING_MIN_PERIODS} rolling test periods for each horizon band; "
                        "single-holdout model selection used")
        steps = np.sqrt(np.arange(1, h + 1))
        lower, upper = np.maximum(fc - Z80 * sig * steps, 0), fc + Z80 * sig * steps
        rf = {"model": model, "backtest_wape": wape_, "sigma": float(sig.max()), "forecast": fc,
              "lower80": lower, "upper80": upper, "holdout_months": len(bt["origins"]),
              "all_scores": {m: s["overall"] for m, s in scores.items()}}
        for s in scores.values():
            s.pop("_near", None)
            s.pop("_far", None)
        selection = {
            "method": "rolling-origin backtest", "origins": bt["origins"], "min_test_periods": ROLLING_MIN_PERIODS,
            "scores": scores, "chosen": {"months_1_3": m1, "months_4_12": m2}, "fallback": fallback,
            "method_outcomes": outcomes, "uncertainty": self._uncertainty(outcomes, scores),
            "no_path_to_profitability": self._no_path_majority(outcomes),
            "rule": f"each method forecasts from every month with {ROLLING_MIN_TRAIN}+ months of history before it "
                    "(one test period per origin), using only data known then; WAPE pooled for months 1-3 and "
                    "months 4-12 ahead; the lowest WAPE wins each band separately (at least "
                    f"{ROLLING_MIN_PERIODS} test periods per band). Intervals use each winner's one-month-ahead "
                    "rolling RMSE.",
        }
        receipts = None
        if comp is not None:
            sched = recv["receipts_forecast"]
            receipts = {"known": comp["known"], "new": comp["new"], "no_invoice": comp["no_invoice"],
                        "summary": {"open_invoices": sched["open_documents"],
                                    "expected_in_horizon": r2(float(comp["known"].sum())),
                                    "expected_by_month": sched["expected_by_month"],
                                    "at_risk_stopped_paying": sched["at_risk_stopped_paying"],
                                    "stopped_parties": sched["stopped_parties"],
                                    "default_days_to_pay": sched["default_days_to_pay"],
                                    "customers_with_own_history": sched["parties_with_own_history"],
                                    "rule": sched["rule"],
                                    "in_selected_forecast": [m for m in ("months_1_3", "months_4_12")
                                                             if chosen.get(m) == INVOICE_METHOD],
                                    "components": {"new_invoicing_model": comp["new_invoicing_model"],
                                                   "no_invoice_model": comp["no_invoice_model"],
                                                   "lag_profile": sched["lag_profile"]}}}
        return {"rf": rf, "selection": selection, "receipts": receipts}

    @staticmethod
    def _commitments(ctx: PipelineContext, full, fmonths: list[str]) -> dict:
        """Financing payments that continue: loan instalments still due on the schedule, and financing outflows
        (owner drawings, interest, repayments without a schedule) made in every one of the last 3 full months, at
        their average of those months."""
        loan = (ctx.documents or {}).get("loan") or {}
        tx = ctx.transactions
        out = tx[(tx["flow"] == FINANCING) & (tx["amount"] < 0)]
        for emi in loan.get("instalment_amounts", []):          # forecast from the schedule instead
            out = out[(out["amount"] + emi).abs() > 1.0]
        recent = list(full[-3:])
        recurring = []
        for cat, g in out.groupby("category"):
            by = (-g.groupby("month")["amount"].sum()).reindex(recent, fill_value=0.0)
            if len(recent) == 3 and (by > 0).all():
                recurring.append({"category": cat, "monthly": r2(float(by.mean()))})
        rec_total = sum(x["monthly"] for x in recurring)
        rows = [{"month": m, "loan_instalments": r2((loan.get("future_by_month") or {}).get(m, 0.0)),
                 "recurring": r2(rec_total)} for m in fmonths]
        for r in rows:
            r["total"] = r2(r["loan_instalments"] + r["recurring"])
        return {"recurring": recurring, "by_month": rows, "loan_file": loan.get("file"),
                "next_12m": r2(sum(r["total"] for r in rows[:12])),
                "rule": "loan instalments from the schedule; other financing payments made in each of the last 3 "
                        "months, at their average"}

    @staticmethod
    def _monte_carlo(rf, ef, cash0, h, n, seed, fin=0.0, floor: float = 0.0) -> dict:
        rng = np.random.default_rng(seed)
        rev_dev = np.cumsum(rng.normal(0, rf["sigma"] or 0.0, (n, h)), axis=1)
        exp_dev = np.cumsum(rng.normal(0, ef["sigma"] or 0.0, (n, h)), axis=1)
        rev = np.maximum(rf["forecast"] + rev_dev, 0)
        exp = np.maximum(ef["forecast"] + exp_dev, 0)
        cash = cash0 + np.cumsum(rev - exp - fin, axis=1)
        went_negative = np.minimum.accumulate(cash, axis=1) < floor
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
    def _confidence(n_months: int, wape, uncertain: bool = False) -> dict:
        if n_months < 6:
            level = "low"
        elif wape is None or wape > 0.25:
            level = "low" if n_months < 12 else "medium"
        elif wape > 0.10:
            level = "medium"
        else:
            level = "high" if n_months >= 12 else "medium"
        capped = uncertain and level == "high"
        if capped:
            level = "medium"
        return {"level": level, "history_months": n_months, "revenue_backtest_wape": r2(wape, 4),
                "capped_by_uncertainty": capped,
                "rule": "high: 12+ months and backtest WAPE <= 10%; medium: WAPE <= 25% or 12+ months; else low; "
                        "at most medium when the forecast uncertainty warning fires"}

    def _category_run_rate(self, ctx: PipelineContext) -> list[dict]:
        cats = ctx.results["financial_summary"]["expense_categories"]
        out = []
        for c in cats:
            rr = c["recent_3m_avg"] if c["recent_3m_avg"] is not None else c["avg_monthly"]
            out.append({"category": c["category"], "monthly_run_rate": r2(rr),
                        "annualised": r2((rr or 0) * 12),
                        "method": "average of the last 3 full months, held flat"})
        return out

    @staticmethod
    def _shortfall_text(ctx, mc, scen) -> str:
        return (f"Paying every overdue and falling-due supplier bill on time takes the account "
                f"{'beyond the overdraft limit' if getattr(ctx.config, 'credit_limit', 0) else 'below zero'} in "
                f"{month_label(scen['base']['cash_negative_month'])}. The cash plan in section 4 of the CFO report shows the amounts and "
                "the path if suppliers keep being paid as late as they are now.")

    def _risks(self, ctx, rf, ef, scen, mc, hist_rev_avg, fc_rev_avg, selection: dict | None = None) -> list[dict]:
        s = ctx.sym
        risks = []
        out_word = ("go beyond the overdraft limit" if getattr(ctx.config, "credit_limit", 0) else "run out of cash")
        outs_word = ("goes beyond the overdraft limit" if getattr(ctx.config, "credit_limit", 0) else "runs out of cash")
        p_neg = float(mc["prob_negative_by_month"][-1])
        if p_neg > 0.05:
            risks.append({"risk": "Cash depletion", "severity": "critical" if p_neg > 0.5 else "high" if p_neg > 0.2
                          else "medium", "metric": {"probability_cash_negative": r2(p_neg, 4)},
                          "explanation": f"{p_neg:.0%} of simulated paths {out_word} within "
                                         f"{ctx.config.forecast_horizon} months"
                                         + (" when supplier bills are paid on their due dates"
                                            if rf["model"] == PLAN_METHOD else "") + "."})
        if scen["base"]["cash_negative_month"]:
            risks.append({"risk": "Base-case cash-out", "severity": "critical",
                          "metric": {"month": scen["base"]["cash_negative_month"]},
                          "explanation": self._shortfall_text(ctx, mc, scen) if rf["model"] == PLAN_METHOD else
                                         f"Even the central forecast {outs_word} before the horizon ends."})
        elif scen["downside"]["cash_negative_month"]:
            risks.append({"risk": "Downside cash-out", "severity": "high",
                          "metric": {"month": scen["downside"]["cash_negative_month"]},
                          "explanation": "If revenue lands at the low end and costs at the high end of the 80% "
                                         f"range, the business {outs_word} within the horizon."})
        npm = (selection or {}).get("no_path_to_profitability")
        agree = npm["majority"] if npm and npm["methods"] else True
        if scen["base"]["breakeven_month"] is None and scen["base"]["total_operating_profit"] < 0 and agree:
            risks.append({"risk": "No path to profitability in horizon", "severity": "high",
                          "metric": {"forecast_operating_profit": scen["base"]["total_operating_profit"],
                                     **({"methods_without_breakeven": npm["without_breakeven"],
                                         "methods": npm["methods"]} if npm else {})},
                          "explanation": "The base forecast never reaches a profitable month"
                                         + (f", and {npm['without_breakeven']} of {npm['methods']} forecasting methods "
                                            "agree" if npm else "") + "; the business depends on new financing or "
                                         "cost changes."})
        unc = (selection or {}).get("uncertainty") or {}
        if unc.get("flag"):
            oc = selection["method_outcomes"]
            a, b = unc["top_two"]
            risks.append({"risk": "Forecast uncertainty", "severity": "medium",
                          "metric": {"top_two_methods": unc["top_two"], "revenue_gap": unc.get("revenue_gap")},
                          "explanation": f"The two best-backtested revenue methods disagree ({'; '.join(unc['reasons'])}): "
                                         f"{a} gives 12-month revenue {fmt_money(oc[a]['revenue_next_12m'], s)} "
                                         f"(break-even {oc[a]['breakeven_month'] or 'none'}), {b} gives "
                                         f"{fmt_money(oc[b]['revenue_next_12m'], s)} (break-even "
                                         f"{oc[b]['breakeven_month'] or 'none'}). Plan for both."})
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
        if 12 <= len(ctx.full_months) < 24 and rf["model"] != PLAN_METHOD:
            risks.append({"risk": "Seasonality not in the forecast", "severity": "low",
                          "metric": {"full_months": len(ctx.full_months)},
                          "explanation": f"{len(ctx.full_months)} months of history; the seasonal models need 24, so "
                                         "festive or seasonal peaks and dips are smoothed out of the monthly path."})
        if len(ctx.full_months) < 6:
            risks.append({"risk": "Short history", "severity": "medium",
                          "metric": {"full_months": len(ctx.full_months)},
                          "explanation": "Fewer than 6 full months of data; forecasts are indicative only."})
        return risks

    def verify(self, d: dict, ctx: PipelineContext) -> list[Check]:
        mf = d["monthly_forecast"]
        h = ctx.config.forecast_horizon
        plan_checks = self._plan_checks(d, ctx) if d.get("cash_plan") else []
        profit_ok = all(abs(m["revenue"]["forecast"] - m["expenses"]["forecast"] - m["operating_profit"]) < 0.05 for m in mf)
        bounds_ok = all(m["revenue"]["lower_80"] <= m["revenue"]["forecast"] + 0.01 <= m["revenue"]["upper_80"] + 0.02
                        and m["expenses"]["lower_80"] <= m["expenses"]["forecast"] + 0.01 <= m["expenses"]["upper_80"] + 0.02
                        for m in mf)
        cash = d["metadata"]["starting_cash"]
        cash_ok = True
        for m in mf:
            cash += m["operating_cash_flow"] - m["financing_payments"]
            cash_ok &= abs(cash - m["cash_balance"]["base"]) < 1.0
        probs = [m["probability_cash_negative"] for m in mf]
        sel = d["methodology"].get("revenue_selection") or {}
        sc, ch = sel.get("scores") or {}, sel.get("chosen") or {}
        rolling = [] if not sc or sel.get("fallback") else [
            self.check_true(f"rolling backtest: {ROLLING_MIN_PERIODS}+ test periods in each horizon band for every "
                            "method", all(x["test_periods_1_3"] >= ROLLING_MIN_PERIODS
                                          and x["test_periods_4_12"] >= ROLLING_MIN_PERIODS for x in sc.values()),
                            f"{len(sel['origins'])} origins"),
            self.check_true("chosen revenue methods have the lowest WAPE in their horizon band",
                            sc[ch["months_1_3"]]["months_1_3"] == min(x["months_1_3"] for x in sc.values())
                            and sc[ch["months_4_12"]]["months_4_12"] == min(x["months_4_12"] for x in sc.values()),
                            f"months 1-3: {ch['months_1_3']}, months 4-12: {ch['months_4_12']}"),
            self.check_true("no-path-to-profitability raised only when most methods agree",
                            not any(r["risk"] == "No path to profitability in horizon" for r in d["risks"])
                            or sel["no_path_to_profitability"]["majority"]),
            self.check_true("forecast uncertainty is flagged MEDIUM when the top two methods disagree",
                            sel["uncertainty"]["flag"] == any(r["risk"] == "Forecast uncertainty"
                                                              and r["severity"] == "medium" for r in d["risks"])),
        ]
        return [*rolling, *plan_checks,
            self.check_true("forecast covers the full horizon", len(mf) == h, f"{len(mf)} of {h} months"),
            self.check_true("operating profit = operating revenue - operating expenses each month", profit_ok),
            self.check_true("forecast lies inside its 80% interval", bounds_ok),
            self.check_true("cash path = starting cash + cumulative cash flow", cash_ok),
            self.check_true("cash-out probability is monotonic and within [0,1]",
                            all(0 <= p <= 1 for p in probs) and all(b >= a - 1e-9 for a, b in zip(probs, probs[1:]))),
            self.check_true("no negative revenue/expense forecasts",
                            all(m["revenue"]["forecast"] >= 0 and m["expenses"]["forecast"] >= 0 for m in mf)),
        ]

    def _plan_checks(self, d: dict, ctx: PipelineContext) -> list[Check]:
        plan, mf, docs = d["cash_plan"], d["monthly_forecast"], ctx.documents
        facts = plan["facts"]
        ok = True
        for key, field in (("layers", "closing_cash"), ("layers_usual_timing", "closing_cash_usual_supplier_delay")):
            cash = d["metadata"]["starting_cash"]
            for i, m in enumerate(mf) if plan[key] else ():
                cash += sum(x["amounts"][i] * (1 if x["direction"] == "in" else -1) for x in plan[key])
                ok &= abs(cash - m["plan"][field]) < 2.0
                ok &= key != "layers" or abs(cash - m["cash_balance"]["base"]) < 2.0
        out = [self.check_true("commitment and trend layers add up to the cash path", ok),
               self.check_true("every ledger row belongs to one forecast layer", facts["rows_without_layer"] == 0)]
        if docs.get("payables") and "payables" in facts:
            out.append(self.check_close("open bills in the forecast = unpaid supplier bills",
                                        facts["payables"]["scheduled"], docs["payables"]["outstanding_total"], tol=1.0))
        if docs.get("receivables"):
            r = facts["receivables"]
            out.append(self.check_close("open invoices in the forecast + at risk = unpaid customer invoices",
                                        r["expected"] + r["at_risk"], docs["receivables"]["outstanding_total"], tol=1.0))
        return out

    def write(self, path: Path, data: dict, ctx: PipelineContext) -> None:
        write_json(path, data)
