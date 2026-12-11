"""Agent 5 - CFO Reporting: combines all agent outputs into one board-ready CFO report."""
from __future__ import annotations

import datetime as _dt
from typing import Any

from ..utils import fmt_money, fmt_money_short, fmt_months, fmt_pct, from_json_number, md_table, month_label
from ..validation import render_data_quality
from .base import Agent, Check, PipelineContext
from .data_analyst import FinancialDataAnalystAgent
from .strategy import FinancialStrategyAgent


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
        rec = fc.get("receipts_from_issued_invoices")
        if rec:
            near = sorted(rec["expected_by_month"].items())
            headline.append(f"Near term: {fmt_money_short(rec['expected_in_horizon'], s)} is expected from "
                            f"{rec['open_invoices']} invoices already issued ("
                            + ", ".join(f"{month_label(m)} {fmt_money_short(v, s)}" for m, v in near)
                            + f"), at each customer's own days-to-pay; "
                            f"{fmt_money_short(rec['at_risk_stopped_paying'], s)} owed by customers who have stopped "
                            "paying is not counted.")
        unc = fc["methodology"].get("revenue_selection", {}).get("uncertainty") or {}
        if unc.get("flag"):
            oc = fc["methodology"]["revenue_selection"]["method_outcomes"]
            headline.append("Forecast uncertainty (MEDIUM): the two best-backtested revenue methods disagree - "
                            + "; ".join(f"{m}: 12-month revenue {fmt_money_short(oc[m]['revenue_next_12m'], s)}, "
                                        f"break-even {month_label(oc[m]['breakeven_month']) if oc[m]['breakeven_month'] else 'none in horizon'}"
                                        for m in unc["top_two"]) + ". Plan for both.")
        rc = fs.get("receivables")
        if rc:
            fired = (rc.get("risk") or {}).get("triggers_fired") or []
            pb = rc.get("payment_behaviour") or {}
            headline.append(
                f"Receivables: {fmt_money_short(rc['outstanding_total'], s)} outstanding, "
                f"{fmt_money_short(rc['overdue_total'], s)} overdue "
                f"({fmt_pct(rc['overdue_share_of_monthly_revenue'])} of monthly revenue"
                + (f", above the {fmt_pct(rc['overdue_risk_threshold'], 0)} risk threshold"
                   if "share of revenue" in fired else "")
                + f"); customers take {rc['collection']['average_days_to_collect']} days to pay on average; "
                f"{len(rc['stopped_paying'])} customer(s) have stopped paying"
                + (f"; {len(pb['chronic_late_payers'])} pay chronically late "
                   f"({fmt_money_short(pb['chronic_cash_tied_up'], s)} of cash held back"
                   + (f"; {', '.join(pb['also_stopped_paying'])} also stopped paying and is counted once, there"
                      if pb.get("also_stopped_paying") else "") + ")"
                   if pb.get("chronic_late_payers") else "")
                + (f". Receivables triggers fired: {', '.join(fired)} (of {len(rc['triggers'])})."
                   if rc.get("triggers") else "."))
        # only savings measured from the data belong here; assumption-based savings are in section 6
        ms = st["savings_scenario"].get("measured") or {}
        if ms.get("monthly_savings"):
            headline.append(f"Measured savings of {fmt_money_short(ms['monthly_savings'], s)}/month would extend "
                            f"runway from {fmt_months(from_json_number(st['savings_scenario']['runway_before']))} to "
                            f"{fmt_months(from_json_number(ms['runway_after']))}.")
        top = st["recommendations"][:3]
        return {"headline": headline,
                "top_actions": [f"{r['title']} ({r['priority']}"
                                + (f"; evidence-based impact {fmt_money_short(r['evidence_impact'], s)}"
                                   if r.get("evidence_impact") else
                                   f"; target: close a {fmt_money_short(r['target_amount'], s)} annual cash gap - "
                                   "a goal, not a measured impact" if r.get("target_amount") else "") + ")"
                                for r in top],
                "checks": [c.__dict__ for c in ctx.checks],
                "generated_on": _dt.date.today().isoformat()}

    @staticmethod
    def _render_methods(fc: dict, s: str) -> list[str]:
        """Rolling-backtest scores per revenue method, the top two side by side when they disagree, and the
        near-term receipts expected from invoices already issued."""
        sel = fc["methodology"].get("revenue_selection")
        if not sel:
            return []
        ch, oc, unc = sel["chosen"], sel["method_outcomes"], sel["uncertainty"]
        L = [f"**Revenue methods, rolling-origin backtest** ({len(sel['origins'])} origins, "
             f"{sel['origins'][0] if sel['origins'] else '-'} to {sel['origins'][-1] if sel['origins'] else '-'}; "
             f"chosen: months 1-3 **{ch['months_1_3']}**, months 4-12 **{ch['months_4_12']}**"
             + (f"; {sel['fallback']}" if sel["fallback"] else "") + ")", "",
             md_table(["Method", "WAPE months 1-3", "Test periods", "WAPE months 4-12", "Test periods",
                       "12-month revenue", "Break-even"],
                      [(m + (" *" if m in ch.values() else ""), fmt_pct(x["months_1_3"]), x["test_periods_1_3"],
                        fmt_pct(x["months_4_12"]), x["test_periods_4_12"],
                        fmt_money(oc[m]["revenue_next_12m"], s),
                        month_label(oc[m]["breakeven_month"]) if oc[m]["breakeven_month"] else "none in horizon")
                       for m, x in sel["scores"].items() if m in oc], "lrrrrrl"), ""]
        if unc.get("flag"):
            L += [f"**[MEDIUM] Forecast uncertainty:** the two best-backtested methods ({' and '.join(unc['top_two'])}) "
                  f"disagree - {'; '.join(unc['reasons'])}. Both are shown:", "",
                  md_table(["Method", "Overall WAPE", "12-month revenue", "12-month operating profit", "Ending cash",
                            "Break-even"],
                           [(m, fmt_pct(sel["scores"][m]["overall"]), fmt_money(oc[m]["revenue_next_12m"], s),
                             fmt_money(oc[m]["operating_profit_next_12m"], s), fmt_money(oc[m]["ending_cash"], s),
                             month_label(oc[m]["breakeven_month"]) if oc[m]["breakeven_month"] else "none in horizon")
                            for m in unc["top_two"]], "lrrrrl"), ""]
        npm = sel["no_path_to_profitability"]
        L += [f"Methods with no profitable month in the horizon: {npm['without_breakeven']} of {npm['methods']} "
              f"({', '.join(npm['methods_without_breakeven']) or 'none'}); the no-path-to-profitability risk is raised "
              "only when most methods agree.", ""]
        rec = fc.get("receipts_from_issued_invoices")
        if rec:
            L += [f"**Near term - expected from invoices already issued:** "
                  f"{fmt_money(rec['expected_in_horizon'], s)} from {rec['open_invoices']} open invoices at each "
                  f"customer's own days-to-pay ({fmt_money(rec['at_risk_stopped_paying'], s)} owed by customers who "
                  "have stopped paying is excluded). This is its own line: it is part of the revenue forecast only "
                  "in the horizon bands where the invoice-receipts method is chosen.", "",
                  md_table(["Month", "Expected from open invoices"],
                           [(month_label(m), fmt_money(v, s)) for m, v in sorted(rec["expected_by_month"].items())]
                           + [("**Total**", f"**{fmt_money(rec['expected_in_horizon'], s)}**")], "lr"), ""]
        return L

    @staticmethod
    def _assumed_figures(st: dict, s: str) -> set[str]:
        """Every assumption-based amount, as the report would print it."""
        vals = [r["assumed_impact"] for r in st["recommendations"] if r.get("assumed_impact")]
        vals += [o["monthly_savings"] for o in st["cost_opportunities"]
                 if o.get("estimate_basis") in ("benchmark", "assumed rate") and o.get("monthly_savings")]
        sc = st["savings_scenario"]
        if sc.get("assumption_based") and sc["monthly_savings"]:
            vals += [sc["monthly_savings"], sc["annual_savings"]]
        return {f(v, s) for v in vals for f in (fmt_money, fmt_money_short)}

    def verify(self, d: dict, ctx: PipelineContext) -> list[Check]:
        fs, cf = ctx.results["financial_summary"], ctx.results["cash_flow"]
        summary = " ".join(d["headline"] + d["top_actions"])
        leaked = sorted(x for x in self._assumed_figures(ctx.results["strategy"], ctx.sym) if x in summary)
        return [
            self.check_true("executive summary holds only evidence-based figures", not leaked,
                            ("assumption-based figures found: " + ", ".join(leaked)) if leaked else ""),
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
        if fs.get("recurring_cost_changes"):
            L += ["", *FinancialDataAnalystAgent.render_cost_changes(fs["recurring_cost_changes"], s)]
        if fs.get("revenue_drops") or fs.get("revenue_drops_seasonal"):
            L += ["", *FinancialDataAnalystAgent.render_revenue_drops(fs.get("revenue_drops") or [], s,
                                                                    "**Revenue drops by stream**",
                                                                    seasonal=fs.get("revenue_drops_seasonal"))]
        cl = fs.get("customer_losses")
        if cl:
            L += ["", *FinancialDataAnalystAgent.render_customer_losses(cl, s, "**Revenue lost from customers**")]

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
              f"Revenue model: **{meth['revenue_model']['model']}** (rolling backtest WAPE "
              f"{fmt_pct(meth['revenue_model']['backtest_wape'])}); expense model: **{meth['expense_model']['model']}** "
              f"(holdout WAPE {fmt_pct(meth['expense_model']['backtest_wape'])}). Forecast confidence: "
              f"**{meth['confidence']['level']}**"
              + (" (capped at medium because the forecast uncertainty warning fired)"
                 if meth["confidence"].get("capped_by_uncertainty") else "") + ".", "", *self._render_methods(fc, s),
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
        L += ["", "## 6. Strategic recommendations", "",
              *FinancialStrategyAgent.render_ranking(st["recommendations"], s), ""]
        for r in st["recommendations"]:
            L += [f"{r['rank']}. **[{r['priority'].upper()}] {r['title']}** - {r['action']}",
                  f"   - *Why:* {r['rationale']} *Impact:* {r['impact']}. *When:* {r['timeframe']}."
                  + (f" *Priority:* {r['priority_reason']}." if r.get("priority_reason") else "")]
        sc = st["savings_scenario"]
        if sc["monthly_savings"]:
            L += ["", f"**Savings scenario{' (assumption-based)' if sc.get('assumption_based') else ''}:** "
                      f"savings of {fmt_money(sc['monthly_savings'], s)}/month ({fmt_money(sc['annual_savings'], s)}"
                      f"/year) would change net burn from {fmt_money(sc['net_burn_before'], s)} to "
                      f"{fmt_money(sc['net_burn_after'], s)} and runway from "
                      f"{fmt_months(from_json_number(sc['runway_before']))} to "
                      f"{fmt_months(from_json_number(sc['runway_after']))}"
                      + (". Estimated from assumed benchmarks and saving rates, not measured from this company's "
                         "data; it is kept out of the executive summary." if sc.get("assumption_based") else ".")]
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
