"""Agent 5 - CFO Reporting: combines all agent outputs into one board-ready CFO report."""
from __future__ import annotations

import datetime as _dt
from typing import Any

from ..utils import fmt_money, fmt_money_short, fmt_months, fmt_pct, from_json_number, md_table, month_label
from ..validation import render_data_quality
from .base import Agent, Check, PipelineContext
from .data_analyst import FinancialDataAnalystAgent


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
        c = t["cash"]
        if t["basis"] == "accrual" and fs.get("receivables"):
            av = fs["receivables"]["accrual_vs_cash"]
            profit_line = (
                f"Operating profit {fmt_money_short(t['operating_profit'], s)} (accrual, "
                f"{fmt_pct(t['operating_margin'])} margin) / {fmt_money_short(c['operating_profit'], s)} (cash, "
                f"{fmt_pct(c['operating_margin'])}) over {fs['period']['months']} months; basis: {t['basis_label']}. "
                f"Accrual revenue {fmt_money_short(av['accrual_total'], s)} - increase in receivables "
                f"{fmt_money_short(av['change_in_outstanding'], s)} = cash revenue {fmt_money_short(av['cash_total'], s)}. "
                f"Other income of {fmt_money_short(t['other_income'], s)} is shown separately, below operating profit.")
        else:
            profit_line = (
                f"Over {fs['period']['months']} months the business earned {fmt_money_short(t['revenue'], s)} of "
                f"operating revenue against {fmt_money_short(t['expenses'], s)} of operating costs: an operating "
                f"{'profit' if t['operating_profit'] >= 0 else 'loss'} of "
                f"{fmt_money_short(abs(t['operating_profit']), s)} ({fmt_pct(t['operating_margin'])} margin; "
                f"{t['basis_label']}). Other income of {fmt_money_short(t['other_income'], s)} is shown separately, "
                "below operating profit.")
        headline = [
            f"Financial health is **{st['health']['status']}** - " + "; ".join(st["health"]["reasons"]) + ".",
            profit_line,
            f"Cash on hand is {fmt_money_short(cf['current_cash'], s)}. "
            + " ".join(f"{v['label'].capitalize()}: net burn {fmt_money_short(v['net_burn'], s)}/month, runway "
                       f"{fmt_months(from_json_number(v['runway_months']))}"
                       + (f" (cash-zero around {month_label(v['cash_zero_month'])})." if v["cash_zero_month"] else ".")
                       for v in b["views"].values()),
            f"Next 12 months (base case, cash basis): operating revenue {fmt_money_short(fsum['revenue_next_12m'], s)}, "
            f"operating profit "
            f"{fmt_money_short(fsum['operating_profit_next_12m'], s)}, ending cash {fmt_money_short(fsum['ending_cash_base'], s)}; "
            f"{fmt_pct(fsum['probability_cash_negative_within_horizon'], 0)} modelled chance of running out of cash.",
        ]
        rc = fs.get("receivables")
        if rc:
            headline.append(
                f"Receivables: {fmt_money_short(rc['outstanding_total'], s)} outstanding, "
                f"{fmt_money_short(rc['overdue_total'], s)} overdue "
                f"({fmt_pct(rc['overdue_share_of_monthly_revenue'])} of monthly revenue"
                + (f", above the {fmt_pct(rc['overdue_risk_threshold'], 0)} risk threshold" if rc["risk"] else "")
                + f"); customers take {rc['collection']['average_days_to_collect']} days to pay on average; "
                f"{len(rc['stopped_paying'])} customer(s) have stopped paying.")
        if st["savings_scenario"]["monthly_savings"]:
            sc = st["savings_scenario"]
            bench = all(o.get("estimate_basis") in ("benchmark", "assumed rate")
                        for o in st["cost_opportunities"] if o["recurring"] and o.get("monthly_savings"))
            headline.append(f"{'Benchmark-based estimate: savings' if bench else 'Identified savings'} of "
                            f"{fmt_money_short(sc['monthly_savings'], s)}/month would extend runway "
                            f"from {fmt_months(from_json_number(sc['runway_before']))} to "
                            f"{fmt_months(from_json_number(sc['runway_after']))}"
                            + (" (estimated from assumed benchmarks and saving rates, not measured)." if bench else "."))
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
        c = t["cash"]
        L += ["", "## 2. Financial performance", "",
              f"Reporting basis: **{t['basis_label']}**. Health status and the break-even plan use the cash view; "
              "growth and margin trends use the reporting basis.", "",
              md_table(["KPI", "Reporting basis", "Cash basis"], [
                  ("Operating revenue", fmt_money(t["revenue"], s), fmt_money(c["revenue"], s)),
                  ("Operating expenses", fmt_money(t["expenses"], s), fmt_money(c["expenses"], s)),
                  ("**Operating profit / (loss)**", f"**{fmt_money(t['operating_profit'], s)}**",
                   f"**{fmt_money(c['operating_profit'], s)}**"),
                  ("Operating margin", fmt_pct(t["operating_margin"]), fmt_pct(c["operating_margin"])),
                  ("Other income (below operating profit)", fmt_money(t["other_income"], s),
                   fmt_money(t["other_income"], s)),
                  ("Operating profit + other income", fmt_money(t["profit_after_other_income"], s),
                   fmt_money(c["operating_profit"] + t["other_income"], s)),
                  ("Avg monthly revenue", fmt_money(t["avg_monthly_revenue"], s), ""),
                  ("Revenue growth (compound monthly)", fmt_pct(tr["revenue"]["cmgr"], 1, True), ""),
                  ("Expense growth (compound monthly)", fmt_pct(tr["expenses"]["cmgr"], 1, True), ""),
              ], "lrr"), "", "**Monthly results**", "",
              md_table(["Month", "Revenue", "Expenses", "Operating profit", "Margin", "Op. profit (cash)"],
                       [(month_label(m["month"]) + ("*" if m["partial"] else ""), fmt_money(m["revenue"], s),
                         fmt_money(m["expenses"], s), fmt_money(m["operating_profit"], s), fmt_pct(m["operating_margin"]),
                         fmt_money(m["operating_profit_cash"], s))
                        for m in fs["monthly"]])]
        if any(m["partial"] for m in fs["monthly"]):
            L.append("\n\\* partial month")
        L += ["", "**Top expense categories**", "",
              md_table(["Category", "Total", "% of expenses", "Trend (3m vs prior 3m)"],
                       [(c["category"], fmt_money(c["total"], s), fmt_pct(c["share_of_expenses"]),
                         fmt_pct(c["recent_change"], 0, True)) for c in fs["expense_categories"][:8]]), ""]
        L += ["**Key findings**", ""] + [f"- {i['finding']}" for i in fs["insights"]]
        if fs["anomalies"]:
            L += ["", "**Top 10 unusual transactions**", "",
                  *FinancialDataAnalystAgent.render_unusual(fs["anomalies"], s)]

        # --- receivables
        L += ["", *(FinancialDataAnalystAgent.render_receivables(fs.get("receivables"), s, "## Receivables")
                    or ["## Receivables", "", "No invoice documents were supplied, so receivables cannot be "
                        "analysed.", ""])]

        # --- cash
        L += ["", "## 3. Cash flow position", "",
              md_table(["Metric", "Value"], [
                  ("Opening cash", f"{fmt_money(cf['opening_cash'], s)} ({cf['opening_cash_basis']})"),
                  ("Net cash from operating activities", fmt_money(cf["totals"]["operating_cf"], s)),
                  ("Net cash from investing activities", fmt_money(cf["totals"]["investing_cf"], s)),
                  ("Net cash from financing activities", fmt_money(cf["totals"]["financing_cf"], s)),
                  ("Current cash", fmt_money(cf["current_cash"], s)),
                  ("Safety buffer target", fmt_money(b["cash_buffer_target"], s)),
              ]), "", "**Burn rate and runway** (last 3 full months)", "",
              md_table(["View", "Gross burn / month", "Net burn / month", "Runway"],
                       [(v["label"].capitalize(), fmt_money(v["gross_burn"], s), fmt_money(v["net_burn"], s),
                         fmt_months(from_json_number(v["runway_months"]))) for v in b["views"].values()]), "",
              "**Investing activities**", "",
              md_table(["Line", "Amount"], [(ln["line"], fmt_money(ln["amount"], s))
                                            for ln in cf["cash_flow_statement"]["investing"]["lines"]]
                       or [("(none)", "")]), ""]
        if cf["shortage_flags"]:
            L += ["**Cash warnings**", ""] + [f"- [{f['severity'].upper()}] {f['issue']}: {f['detail']}"
                                               for f in cf["shortage_flags"]]

        # --- forecast
        L += ["", "## 4. Forecasts", "",
              f"Revenue model: **{meth['revenue_model']['model']}** (holdout WAPE "
              f"{fmt_pct(meth['revenue_model']['backtest_wape'])}); expense model: **{meth['expense_model']['model']}** "
              f"(holdout WAPE {fmt_pct(meth['expense_model']['backtest_wape'])}). Forecast confidence: "
              f"**{meth['confidence']['level']}**.", "",
              md_table(["Month", "Revenue", "Revenue 80% range", "Expenses", "Operating profit", "Cash (base)",
                        "Cash (downside)", "P(cash<0)"],
                       [(month_label(m["month"]), fmt_money(m["revenue"]["forecast"], s),
                         f"{fmt_money(m['revenue']['lower_80'], s)} - {fmt_money(m['revenue']['upper_80'], s)}",
                         fmt_money(m["expenses"]["forecast"], s), fmt_money(m["operating_profit"], s),
                         fmt_money(m["cash_balance"]["base"], s), fmt_money(m["cash_balance"]["downside"], s),
                         fmt_pct(m["probability_cash_negative"], 0)) for m in fc["monthly_forecast"]]), "",
              md_table(["Scenario", "Revenue (horizon)", "Operating profit (horizon)", "Ending cash", "Cash-out month",
                        "First profitable month"],
                       [(k.title(), fmt_money(x["total_revenue"], s), fmt_money(x["total_operating_profit"], s),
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
              f"- Files analysed: {', '.join(v.files_read + ([v.settings['file'] + ' (settings)'] if v.settings else []))}",
              *([f"- Settings from {v.settings['file']}: currency {v.settings['currency']}, period "
                 f"{v.settings['period_start']} to {v.settings['period_end']}, opening cash "
                 f"{fmt_money(v.settings['opening_cash'], s, 2)} ({v.settings['opening_cash_source']})"]
                if v.settings else []),
              *([f"- Files not counted again (their money is already in the files analysed, or they hold no "
                 f"money flows): {', '.join(f'{k} ({r})' for k, r in v.files_excluded.items())}"]
                if getattr(v, "files_excluded", None) else []),
              f"- Rows loaded / valid: {v.rows_loaded:,} / {v.rows_valid:,}; warnings: {len(v.warnings)}",
              "- Full validation log: `output/validation/data_validation_report.md`", "",
              *render_data_quality(v.data_quality, s, "### Data quality score", max_rows=20),
              "## Appendix B - Integrity checks", "",
              f"{sum(c['passed'] for c in checks)} of {len(checks)} automated checks passed. Each agent's output is "
              "reconciled before the next agent may use it.", "",
              md_table(["Agent", "Check", "Result", "Detail"],
                       [(c["agent"], c["name"], "PASS" if c["passed"] else "FAIL", c["detail"]) for c in checks],
                       "llll"), "",
              "## Appendix C - Methodology", "",
              "- All arithmetic is performed in Python (pandas/numpy); no figure in this report is produced by a "
              "language model.",
              f"- Profit, margin and growth: {t['basis_label']} (company_profile.json reporting_basis: "
              f"{ctx.documents.get('reporting_basis_requested', 'auto') if ctx.documents else 'auto'}). Cash flow, "
              "burn, runway, health status and the break-even plan are always cash basis. Forecasts project cash "
              "receipts and payments.",
              f"- {meth['model_selection']}", f"- {meth['intervals']}", f"- {meth['monte_carlo']}",
              "- Supporting detail: `output/insights/financial_summary.md`, `output/analysis/cash_flow_analysis.md`, "
              "`output/forecasts/financial_forecast.json`, `output/strategy/financial_strategy.md`.", "",
              "*This report is decision support generated from the supplied data. It is not audited and is not "
              "accounting, tax or investment advice.*", ""]
        return "\n".join(L)
