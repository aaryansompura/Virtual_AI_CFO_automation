"""Agent 2 - Cash Flow Analyst: inflows/outflows, operating cash flow, burn, cash balance, shortages."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ..analytics import coefficient_of_variation
from ..classification import FIN_IN, FIN_OUT, INVESTING, NON_FLOW, OPENING, OPERATING_FLOWS, OPEX
from ..utils import fmt_money, fmt_months, fmt_pct, md_table, month_label, r2, safe_div
from .base import Agent, Check, PipelineContext


class CashFlowAnalystAgent(Agent):
    key = "cash_flow"
    name = "Cash Flow Analyst"
    output_file = "analysis/cash_flow_analysis.md"
    requires = ("financial_summary",)

    def analyze(self, ctx: PipelineContext) -> dict[str, Any]:
        cfg = ctx.config
        tx = ctx.transactions
        months, full = ctx.months, ctx.full_months
        flows = tx[~tx["flow"].isin(NON_FLOW)]

        def monthly(mask) -> pd.Series:
            return flows[mask].groupby("month")["amount"].sum().reindex(months, fill_value=0.0)

        inflows = monthly(flows["amount"] > 0)
        outflows = -monthly(flows["amount"] < 0)
        operating = monthly(flows["flow"].isin(OPERATING_FLOWS))
        investing = monthly(flows["flow"] == INVESTING)
        financing = monthly(flows["flow"].isin([FIN_IN, FIN_OUT]))
        net = operating + investing + financing
        op_out = -monthly(flows["flow"] == OPEX)  # gross operating spend net of refunds

        opening, basis = self._opening_cash(ctx, float(net.sum()))
        closing = opening + net.cumsum()
        current_cash = float(closing.iloc[-1])

        # -- burn (full months only, last 3)
        window = full[-3:] if len(full) else months[-3:]
        gross_burn = float(op_out.reindex(window).mean())
        free_cf = (operating + investing).reindex(window)
        avg_free_cf = float(free_cf.mean())
        net_burn = max(0.0, -avg_free_cf)
        if net_burn > 0:
            runway = current_cash / net_burn if current_cash > 0 else 0.0
        else:
            runway = math.inf
        last_period = months[-1]
        zero_month = (str(last_period + math.ceil(runway)) if math.isfinite(runway) and runway > 0
                      else (str(last_period) if runway == 0 else None))

        buffer = cfg.cash_buffer_months * gross_burn
        # simple straight-line projection at the current net burn (the Forecasting agent refines this)
        projection = []
        for h in range(1, cfg.forecast_horizon + 1):
            projection.append({"month": str(last_period + h), "projected_cash": r2(current_cash - net_burn * h)})
        below_buffer = next((p["month"] for p in projection if p["projected_cash"] < buffer), None)
        below_zero = next((p["month"] for p in projection if p["projected_cash"] < 0), None)

        table = []
        for m in months:
            table.append({"month": str(m), "inflows": r2(inflows[m]), "outflows": r2(outflows[m]),
                          "operating_cf": r2(operating[m]), "investing_cf": r2(investing[m]),
                          "financing_cf": r2(financing[m]), "net_cash_flow": r2(net[m]),
                          "closing_cash": r2(closing[m]), "partial": str(m) in ctx.validation.partial_months})

        hist_negative = [str(m) for m in months if closing[m] < 0]
        neg_op_months = int((operating.reindex(full) < 0).sum())
        revenue_total = ctx.results["financial_summary"]["totals"]["revenue"]

        shortages = []
        if current_cash < 0:
            shortages.append({"severity": "critical", "issue": "Cash balance is negative",
                              "detail": f"Current cash is {fmt_money(current_cash, ctx.sym)}."})
        if hist_negative:
            shortages.append({"severity": "high", "issue": "Cash went negative in the past",
                              "detail": "Closing cash below zero in: " + ", ".join(month_label(m) for m in hist_negative)})
        if below_zero:
            shortages.append({"severity": "critical" if runway < 6 else "high",
                              "issue": "Projected cash-out within the forecast horizon",
                              "detail": f"At the current net burn of {fmt_money(net_burn, ctx.sym)}/month cash runs "
                                        f"out around {month_label(below_zero)} ({fmt_months(runway)})."})
        if below_buffer and below_buffer != below_zero:
            shortages.append({"severity": "medium", "issue": "Cash falls below the safety buffer",
                              "detail": f"Buffer = {cfg.cash_buffer_months:g} months of gross burn = "
                                        f"{fmt_money(buffer, ctx.sym)}; projected to be breached around "
                                        f"{month_label(below_buffer)}."})
        if current_cash >= 0 and current_cash < buffer:
            shortages.append({"severity": "high", "issue": "Cash already below the safety buffer",
                              "detail": f"{fmt_money(current_cash, ctx.sym)} vs buffer {fmt_money(buffer, ctx.sym)}."})
        cv = coefficient_of_variation(operating.reindex(full))
        if cv is not None and cv > 0.5 and len(full) >= 4:
            shortages.append({"severity": "medium", "issue": "Volatile operating cash flow",
                              "detail": f"Coefficient of variation {cv:.2f}: month-to-month swings make "
                                        "timing shortfalls likely even if the average looks fine."})

        data = {
            "opening_cash": r2(opening), "opening_cash_basis": basis,
            "current_cash": r2(current_cash), "as_of_month": str(last_period),
            "totals": {"inflows": r2(float(inflows.sum())), "outflows": r2(float(outflows.sum())),
                       "operating_cf": r2(float(operating.sum())), "investing_cf": r2(float(investing.sum())),
                       "financing_cf": r2(float(financing.sum())), "net_cash_flow": r2(float(net.sum()))},
            "burn": {"window_months": [str(m) for m in window],
                     "gross_burn": r2(gross_burn), "net_burn": r2(net_burn),
                     "avg_free_cash_flow": r2(avg_free_cf),
                     "runway_months": r2(runway) if math.isfinite(runway) else math.inf,
                     "cash_zero_month": zero_month,
                     "cash_buffer_target": r2(buffer),
                     "status": "cash-generative" if net_burn == 0 else "burning"},
            "metrics": {"operating_cf_margin": r2(safe_div(float(operating.sum()), revenue_total), 4),
                        "negative_operating_months": neg_op_months, "full_months": len(full),
                        "operating_cf_volatility_cv": r2(cv, 3),
                        "best_month": {"month": str(net.idxmax()), "net": r2(float(net.max()))},
                        "worst_month": {"month": str(net.idxmin()), "net": r2(float(net.min()))}},
            "monthly": table,
            "simple_projection": projection,
            "projection_breaches": {"below_buffer": below_buffer, "below_zero": below_zero},
            "shortage_flags": shortages,
        }
        return data

    def _opening_cash(self, ctx: PipelineContext, total_net_flow: float) -> tuple[float, str]:
        tx = ctx.transactions
        if ctx.config.opening_cash is not None:
            return float(ctx.config.opening_cash), "company_profile.json / --opening-cash (provided)"
        bal = tx.dropna(subset=["balance"])
        if not bal.empty:
            last = bal.sort_values(["date", "source_row"]).groupby("source").tail(1)
            current = float(last["balance"].sum())
            return current - total_net_flow, (f"derived from the running balance column ({len(last)} account(s)): "
                                               "opening = latest balance - net flows")
        op = tx[tx["flow"] == OPENING]
        if not op.empty:
            return float(op["amount"].sum()), "opening balance line in the data"
        ctx.validation.add("warning", "opening_cash_unknown",
                           "No opening cash balance was provided, so cash balances assume the account started at 0 "
                           "on the first day of data. Set opening_cash in input/company_profile.json for an exact "
                           "balance and runway.")
        return 0.0, "ASSUMED 0 - no balance information supplied"

    def verify(self, d: dict, ctx: PipelineContext) -> list[Check]:
        t = d["totals"]
        fs = ctx.results["financial_summary"]["totals"]
        return [
            self.check_finite("cash totals are numeric", t),
            self.check_close("inflows - outflows = net cash flow", t["inflows"] - t["outflows"], t["net_cash_flow"],
                             tol=1.0),
            self.check_close("operating + investing + financing = net", t["operating_cf"] + t["investing_cf"]
                             + t["financing_cf"], t["net_cash_flow"], tol=1.0),
            self.check_close("closing cash = opening + net flow", d["opening_cash"] + t["net_cash_flow"],
                             d["current_cash"], tol=1.0),
            self.check_close("operating CF matches Agent 1 net profit (cash basis)", t["operating_cf"],
                             fs["net_profit"], tol=1.0),
            self.check_true("burn figures are non-negative", d["burn"]["gross_burn"] >= 0 and d["burn"]["net_burn"] >= 0,
                            f"gross {d['burn']['gross_burn']}, net {d['burn']['net_burn']}"),
        ]

    def render(self, d: dict, ctx: PipelineContext) -> str:
        s = ctx.sym
        b, t, m = d["burn"], d["totals"], d["metrics"]
        runway = b["runway_months"]
        L = [f"# Cash Flow Analysis - {ctx.config.company_name}", "",
             f"*Agent 2: {self.name} | Cash position as of end of {month_label(d['as_of_month'])} | "
             "All figures computed in Python.*", "",
             "## Cash position", "",
             md_table(["Metric", "Value", "How it is calculated"], [
                 ("Opening cash", fmt_money(d["opening_cash"], s), d["opening_cash_basis"]),
                 ("Current cash balance", fmt_money(d["current_cash"], s), "Opening cash + all net cash flows"),
                 ("Gross burn (avg / month)", fmt_money(b["gross_burn"], s),
                  f"Mean operating expenses over {', '.join(month_label(x) for x in b['window_months'])}"),
                 ("Net burn (avg / month)", fmt_money(b["net_burn"], s),
                  "-(operating + investing cash flow), same window; 0 if cash-generative"),
                 ("Runway", fmt_months(runway), "Current cash / net burn"),
                 ("Estimated cash-zero month", month_label(b["cash_zero_month"]) if b["cash_zero_month"] else "n/a",
                  "Last data month + runway"),
                 ("Safety buffer target", fmt_money(b["cash_buffer_target"], s),
                  f"{ctx.config.cash_buffer_months:g} months x gross burn"),
             ], "lrl"), "",
             "## Cash flow summary (whole period)", "",
             md_table(["Component", "Amount"], [
                 ("Total cash inflows", fmt_money(t["inflows"], s)),
                 ("Total cash outflows", fmt_money(-t["outflows"], s)),
                 ("Operating cash flow", fmt_money(t["operating_cf"], s)),
                 ("Investing cash flow", fmt_money(t["investing_cf"], s)),
                 ("Financing cash flow", fmt_money(t["financing_cf"], s)),
                 ("**Net change in cash**", f"**{fmt_money(t['net_cash_flow'], s)}**"),
             ]), "",
             f"- Operating cash-flow margin: **{fmt_pct(m['operating_cf_margin'])}** (operating cash flow / revenue).",
             f"- Months with negative operating cash flow: **{m['negative_operating_months']} of {m['full_months']}** "
             "full months.",
             f"- Best month: {month_label(m['best_month']['month'])} ({fmt_money(m['best_month']['net'], s)}); "
             f"worst month: {month_label(m['worst_month']['month'])} ({fmt_money(m['worst_month']['net'], s)}).",
             "", "## Monthly cash flow", "",
             md_table(["Month", "Inflows", "Outflows", "Operating CF", "Investing CF", "Financing CF", "Net",
                       "Closing cash"],
                      [(month_label(r["month"]) + (" (partial)" if r["partial"] else ""), fmt_money(r["inflows"], s),
                        fmt_money(-r["outflows"], s), fmt_money(r["operating_cf"], s), fmt_money(r["investing_cf"], s),
                        fmt_money(r["financing_cf"], s), fmt_money(r["net_cash_flow"], s),
                        fmt_money(r["closing_cash"], s)) for r in d["monthly"]]), "",
             "## Potential cash shortages", ""]
        if d["shortage_flags"]:
            for f in d["shortage_flags"]:
                L.append(f"- **[{f['severity'].upper()}] {f['issue']}** - {f['detail']}")
        else:
            L.append("- No cash shortage indicators: cash is positive, above the safety buffer and not projected "
                     "to run out within the horizon at the current burn rate.")
        L += ["", "## Straight-line projection at current net burn", "",
              "This assumes no revenue growth and no new financing - a deliberately simple stress view. The "
              "Forecasting agent produces a trend-based forecast with uncertainty ranges.", "",
              md_table(["Month", "Projected cash"], [(month_label(p["month"]), fmt_money(p["projected_cash"], s))
                                                     for p in d["simple_projection"]]), "",
              "## Method notes", "",
              "- Operating = revenue + operating expenses; investing = capex; financing = equity, loans, "
              "repayments, distributions. Internal transfers and opening-balance lines are not cash flows.",
              "- Burn rates use the last 3 *full* months so a partial month cannot understate spend.", ""]
        return "\n".join(L)
