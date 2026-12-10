"""Agent 5 - CFO Reporting: combines all agent outputs into one board-ready CFO report."""
from __future__ import annotations

import datetime as _dt
from typing import Any

from ..utils import fmt_money, fmt_months, fmt_pct, from_json_number, md_table, month_label
from .base import Agent, Check, PipelineContext


class CFOReportingAgent(Agent):
    key = "cfo_report"
    name = "CFO Reporting"
    output_file = "reports/cfo_report.md"
    requires = ("financial_summary", "cash_flow", "forecast", "strategy")

    def analyze(self, ctx: PipelineContext) -> dict[str, Any]:
        fs, cf, fc, st = (ctx.results[k] for k in ("financial_summary", "cash_flow", "forecast", "strategy"))
        s = ctx.sym
        t, b, fsum = fs["totals"], cf["burn"], fc["summary"]
        runway = from_json_number(b["runway_months"])
        headline = [
            f"Financial health is **{st['health']['status']}** - " + "; ".join(st["health"]["reasons"]) + ".",
            f"Over {fs['period']['months']} months the business earned {fmt_money(t['revenue'], s)} of revenue against "
            f"{fmt_money(t['expenses'], s)} of operating costs: a net {'profit' if t['net_profit'] >= 0 else 'loss'} of "
            f"{fmt_money(abs(t['net_profit']), s)} ({fmt_pct(t['net_margin'])} margin).",
            f"Cash on hand is {fmt_money(cf['current_cash'], s)} with net burn of {fmt_money(b['net_burn'], s)}/month "
            f"-> runway {fmt_months(runway)}"
            + (f" (cash-zero around {month_label(b['cash_zero_month'])})." if b["cash_zero_month"] else "."),
            f"Next 12 months (base case): revenue {fmt_money(fsum['revenue_next_12m'], s)}, net "
            f"{fmt_money(fsum['net_profit_next_12m'], s)}, ending cash {fmt_money(fsum['ending_cash_base'], s)}; "
            f"{fmt_pct(fsum['probability_cash_negative_within_horizon'], 0)} modelled chance of running out of cash.",
        ]
        if st["savings_scenario"]["monthly_savings"]:
            sc = st["savings_scenario"]
            headline.append(f"Identified savings of {fmt_money(sc['monthly_savings'], s)}/month would extend runway "
                            f"from {fmt_months(from_json_number(sc['runway_before']))} to "
                            f"{fmt_months(from_json_number(sc['runway_after']))}.")
        top = st["recommendations"][:3]
        return {"headline": headline, "top_actions": [f"{r['title']} ({r['priority']})" for r in top],
                "checks": [c.__dict__ for c in ctx.checks],
                "generated_on": _dt.date.today().isoformat()}

    def verify(self, d: dict, ctx: PipelineContext) -> list[Check]:
        fs, cf = ctx.results["financial_summary"], ctx.results["cash_flow"]
        return [
            self.check_true("all upstream integrity checks passed",
                            all(c["passed"] or not c["critical"] for c in d["checks"]),
                            f"{sum(c['passed'] for c in d['checks'])}/{len(d['checks'])} passed"),
            self.check_true("report period matches validated data",
                            fs["period"]["start"] == ctx.validation.date_start and cf["as_of_month"] == ctx.validation.months[-1]),
        ]

    def render(self, d: dict, ctx: PipelineContext) -> str:
        fs, cf, fc, st = (ctx.results[k] for k in ("financial_summary", "cash_flow", "forecast", "strategy"))
        s = ctx.sym
        t, b, fsum, meth = fs["totals"], cf["burn"], fc["summary"], fc["methodology"]
        v = ctx.validation
        L = [f"# CFO Report - {ctx.config.company_name}", "",
             f"**Reporting period:** {v.date_start} to {v.date_end} | **Prepared:** {d['generated_on']} | "
             f"**Prepared by:** Virtual CFO multi-agent system | **Data quality:** {v.data_quality_score}/100", "",
             "---", "", "## 1. Executive summary", ""]
        L += [f"- {h}" for h in d["headline"]]
        L += ["", "**Top priorities:**", ""] + [f"{i}. {a}" for i, a in enumerate(d["top_actions"], 1)]

        # --- performance
        tr = fs["trends"]
        L += ["", "## 2. Financial performance", "",
              md_table(["KPI", "Value"], [
                  ("Revenue", fmt_money(t["revenue"], s)), ("Operating expenses", fmt_money(t["expenses"], s)),
                  ("Net profit / (loss)", fmt_money(t["net_profit"], s)), ("Net margin", fmt_pct(t["net_margin"])),
                  ("Avg monthly revenue", fmt_money(t["avg_monthly_revenue"], s)),
                  ("Revenue growth (compound monthly)", fmt_pct(tr["revenue"]["cmgr"], 1, True)),
                  ("Expense growth (compound monthly)", fmt_pct(tr["expenses"]["cmgr"], 1, True)),
              ]), "", "**Monthly results**", "",
              md_table(["Month", "Revenue", "Expenses", "Net", "Margin"],
                       [(month_label(m["month"]) + ("*" if m["partial"] else ""), fmt_money(m["revenue"], s),
                         fmt_money(m["expenses"], s), fmt_money(m["net_profit"], s), fmt_pct(m["net_margin"]))
                        for m in fs["monthly"]])]
        if any(m["partial"] for m in fs["monthly"]):
            L.append("\n\\* partial month")
        L += ["", "**Top expense categories**", "",
              md_table(["Category", "Total", "% of expenses", "Trend (3m vs prior 3m)"],
                       [(c["category"], fmt_money(c["total"], s), fmt_pct(c["share_of_expenses"]),
                         fmt_pct(c["recent_change"], 0, True)) for c in fs["expense_categories"][:8]]), ""]
        L += ["**Key findings**", ""] + [f"- {i['finding']}" for i in fs["insights"]]

        # --- cash
        L += ["", "## 3. Cash flow position", "",
              md_table(["Metric", "Value"], [
                  ("Current cash", fmt_money(cf["current_cash"], s)),
                  ("Opening cash basis", cf["opening_cash_basis"]),
                  ("Operating cash flow (period)", fmt_money(cf["totals"]["operating_cf"], s)),
                  ("Financing cash flow (period)", fmt_money(cf["totals"]["financing_cf"], s)),
                  ("Gross burn / month", fmt_money(b["gross_burn"], s)),
                  ("Net burn / month", fmt_money(b["net_burn"], s)),
                  ("Runway", fmt_months(from_json_number(b["runway_months"]))),
                  ("Safety buffer target", fmt_money(b["cash_buffer_target"], s)),
              ]), ""]
        if cf["shortage_flags"]:
            L += ["**Cash warnings**", ""] + [f"- [{f['severity'].upper()}] {f['issue']}: {f['detail']}"
                                               for f in cf["shortage_flags"]]

        # --- forecast
        L += ["", "## 4. Forecasts", "",
              f"Revenue model: **{meth['revenue_model']['model']}** (holdout WAPE "
              f"{fmt_pct(meth['revenue_model']['backtest_wape'])}); expense model: **{meth['expense_model']['model']}** "
              f"(holdout WAPE {fmt_pct(meth['expense_model']['backtest_wape'])}). Forecast confidence: "
              f"**{meth['confidence']['level']}**.", "",
              md_table(["Month", "Revenue", "Revenue 80% range", "Expenses", "Net", "Cash (base)",
                        "Cash (downside)", "P(cash<0)"],
                       [(month_label(m["month"]), fmt_money(m["revenue"]["forecast"], s),
                         f"{fmt_money(m['revenue']['lower_80'], s)} - {fmt_money(m['revenue']['upper_80'], s)}",
                         fmt_money(m["expenses"]["forecast"], s), fmt_money(m["net_profit"], s),
                         fmt_money(m["cash_balance"]["base"], s), fmt_money(m["cash_balance"]["downside"], s),
                         fmt_pct(m["probability_cash_negative"], 0)) for m in fc["monthly_forecast"]]), "",
              md_table(["Scenario", "Revenue (horizon)", "Net profit (horizon)", "Ending cash", "Cash-out month",
                        "First profitable month"],
                       [(k.title(), fmt_money(x["total_revenue"], s), fmt_money(x["total_net_profit"], s),
                         fmt_money(x["ending_cash"], s), month_label(x["cash_negative_month"]) if x["cash_negative_month"]
                         else "none", month_label(x["breakeven_month"]) if x["breakeven_month"] else "none")
                        for k, x in fc["scenarios"].items()]), "",
              "*Downside = revenue at the low end and expenses at the high end of their 80% ranges; upside the "
              "reverse. No new financing is assumed.*"]

        # --- risks
        L += ["", "## 5. Financial risks", ""]
        L += [f"- **[{r['severity'].upper()}] {r['risk']}** - {r['detail']}" for r in st["risks"]] or ["- None material."]

        # --- recommendations
        L += ["", "## 6. Strategic recommendations", ""]
        for r in st["recommendations"]:
            L += [f"{r['rank']}. **[{r['priority'].upper()}] {r['title']}** - {r['action']}",
                  f"   - *Why:* {r['rationale']} *Impact:* {r['impact']}. *When:* {r['timeframe']}."]
        if st["overspending"]:
            L += ["", "**Overspending signals:** " + " ".join(o["explanation"] for o in st["overspending"][:4])]

        # --- appendix
        checks = d["checks"]
        L += ["", "---", "", "## Appendix A - Data & validation", "",
              f"- Files analysed: {', '.join(v.files_read)}",
              f"- Rows loaded / valid: {v.rows_loaded:,} / {v.rows_valid:,}; warnings: {len(v.warnings)}",
              "- Full validation log: `output/validation/data_validation_report.md`", "",
              "## Appendix B - Integrity checks", "",
              f"{sum(c['passed'] for c in checks)} of {len(checks)} automated checks passed. Each agent's output is "
              "reconciled before the next agent may use it.", "",
              md_table(["Agent", "Check", "Result", "Detail"],
                       [(c["agent"], c["name"], "PASS" if c["passed"] else "FAIL", c["detail"]) for c in checks],
                       "llll"), "",
              "## Appendix C - Methodology", "",
              "- All arithmetic is performed in Python (pandas/numpy); no figure in this report is produced by a "
              "language model.",
              "- Cash-basis accounting: revenue and costs are recognised when cash moves.",
              f"- {meth['model_selection']}", f"- {meth['intervals']}", f"- {meth['monte_carlo']}",
              "- Supporting detail: `output/insights/financial_summary.md`, `output/analysis/cash_flow_analysis.md`, "
              "`output/forecasts/financial_forecast.json`, `output/strategy/financial_strategy.md`.", "",
              "*This report is decision support generated from the supplied data. It is not audited and is not "
              "accounting, tax or investment advice.*", ""]
        return "\n".join(L)
