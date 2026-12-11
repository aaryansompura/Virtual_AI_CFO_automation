"""Agent 4 - Financial Strategy: cost optimisation, overspending, risks, improvements, recommendations.

Every recommendation carries the numbers that triggered it and, where a saving is estimated, the
assumption behind the estimate, so a reader can check or override the reasoning.
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from ..classification import OPEX
from ..utils import fmt_money, fmt_months, fmt_pct, from_json_number, md_table, month_label, r2, safe_div
from .base import Agent, Check, PipelineContext

PRIORITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
SAAS_SAVINGS_ASSUMPTION = 0.15      # share of recurring software spend typically recoverable by an audit
CLOUD_SAVINGS_ASSUMPTION = 0.20     # rightsizing / reserved capacity on cloud spend
OVERSPEND_CLOSE_ASSUMPTION = 0.50   # share of the gap to benchmark assumed closable in 1-2 quarters
MATERIALITY = 0.01                  # ignore gaps smaller than 1% of monthly operating expenses
BENCHMARK_BASES = {"benchmark", "assumed rate"}   # estimates that rest on assumed benchmarks / rates
FIRED_SEVERITIES = {"critical", "high", "medium"}  # a linked risk at one of these levels has "fired"
# confidence that the measured impact is realised (0-1); the basis is stated on every recommendation
CONFIDENCE = {
    "financing": (0.9, "cash need measured from the ledger's burn and cash balance"),
    "duplicates": (0.7, "measured duplicates; recovery needs the payee to confirm"),
    "collect_open": (0.8, "overdue invoices from customers still paying"),
    "collect_stopped": (0.3, "overdue invoices from customers who have stopped paying"),
    "late_payers": (0.6, "measured lateness; depends on customers accepting firmer terms"),
    "accelerating": (0.5, "measured growth in spend; only part of it is discretionary"),
    "break_even": (0.5, "measured cash gap; closing it needs several levers"),
    "concentration": (0.25, "revenue at risk from one customer, not a gain"),
    "assumed": (0.3, "impact rests on an assumed benchmark or saving rate"),
}


def _vendor(desc: str) -> str:
    d = re.sub(r"\b[\w-]*\d[\w-]*\b", " ", str(desc).lower())
    d = re.sub(r"[^a-z& ]", " ", d)
    words = [w for w in d.split() if w not in {"inc", "llc", "ltd", "payment", "invoice", "subscription",
                                                  "monthly", "annual", "charge", "bill", "the", "com", "www"}]
    return " ".join(words[:3]).title() or "Unknown"


def _action_for(o: dict) -> str:
    if not o["recurring"]:
        return "Confirm each item with the vendor and request refunds or credits."
    if o["category"] == "Software & SaaS":
        return "Cancel unused seats, consolidate overlapping tools and move key tools to annual contracts."
    if o["category"] == "Cloud & Hosting":
        return ("Buy reserved/committed capacity for steady workloads, rightsize instances, delete idle "
                "resources and set cost alerts per environment.")
    return f"Set a monthly budget cap for {o['category']}, name an owner and review ROI per vendor."


class FinancialStrategyAgent(Agent):
    key = "strategy"
    name = "Financial Strategy"
    output_file = "strategy/financial_strategy.md"
    requires = ("financial_summary", "cash_flow", "forecast")

    def analyze(self, ctx: PipelineContext) -> dict[str, Any]:
        fs, cf, fc = (ctx.results[k] for k in ("financial_summary", "cash_flow", "forecast"))
        s = ctx.sym
        cfg = ctx.config
        monthly = [m for m in fs["monthly"] if not m["partial"]]
        recent_rev = float(np.mean([m["revenue"] for m in monthly[-3:]])) if monthly else 0.0
        rev_change = fs["trends"]["revenue"]["recent_change"]
        total_exp_recent = float(np.mean([m["expenses"] for m in monthly[-3:]])) if monthly else 0.0

        overspending, opportunities = [], []

        # ---- 1. categories above benchmark share of revenue, or accelerating faster than revenue
        for c in fs["expense_categories"]:
            recent = c["recent_3m_avg"] if c["recent_3m_avg"] is not None else c["avg_monthly"]
            if not recent or recent <= 0:
                continue
            bench = cfg.benchmarks.get(c["std_category"])
            share = safe_div(recent, recent_rev)
            excess = recent - (bench or 0) * recent_rev
            material = excess >= MATERIALITY * total_exp_recent
            if bench is not None and share is not None and share > bench and recent_rev > 0 and material:
                overspending.append({"category": c["category"], "std_category": c["std_category"],
                                     "type": "above benchmark",
                                     "recent_monthly": r2(recent), "share_of_revenue": r2(share, 4),
                                     "benchmark": bench, "excess_monthly": r2(excess),
                                     "explanation": f"{c['category']} runs at {fmt_pct(share)} of revenue "
                                                    f"({fmt_money(recent, s)}/month) vs a {fmt_pct(bench, 0)} "
                                                    f"reference ceiling - {fmt_money(excess, s)}/month above it."})
                if c["std_category"] != "Payroll":
                    opportunities.append({
                        "title": f"Bring {c['category']} closer to benchmark",
                        "category": c["std_category"], "monthly_savings": r2(excess * OVERSPEND_CLOSE_ASSUMPTION),
                        "recurring": True, "estimate_basis": "benchmark",
                        "basis": f"{OVERSPEND_CLOSE_ASSUMPTION:.0%} of the {fmt_money(excess, s)}/month gap to the "
                                 f"{fmt_pct(bench, 0)}-of-revenue reference (assumption)."})
            ch = c["recent_change"]
            hurdle = max(0.25, (rev_change or 0) + 0.15)
            if ch is not None and ch > hurdle and recent > 0.02 * total_exp_recent:
                growth_amt = recent - (c["prior_3m_avg"] or 0)
                overspending.append({"category": c["category"], "std_category": c["std_category"],
                                     "type": "accelerating spend",
                                     "recent_monthly": r2(recent), "recent_change": r2(ch, 4),
                                     "revenue_change": r2(rev_change, 4), "excess_monthly": r2(growth_amt),
                                     "explanation": f"{c['category']} rose {fmt_pct(ch, 0, True)} (last 3 months vs "
                                                    f"prior 3) while revenue moved {fmt_pct(rev_change, 0, True)}; "
                                                    f"+{fmt_money(growth_amt, s)}/month."})

        # ---- 2. recurring software / cloud subscriptions
        tx = ctx.transactions
        sw = tx[(tx["flow"] == OPEX) & tx["std_category"].isin(["Software & SaaS", "Cloud & Hosting"])]
        subs = []
        if not sw.empty:
            full = set(str(m) for m in ctx.full_months[-3:])
            sw = sw.assign(vendor=[_vendor(d) for d in sw["description"]], m=sw["month"].astype(str))
            for (cat, vendor), g in sw.groupby(["std_category", "vendor"]):
                months_active = g["m"].nunique()
                if months_active >= 2:
                    recent_total = -g[g["m"].isin(full)]["amount"].sum()
                    subs.append({"vendor": vendor, "category": cat, "months_billed": int(months_active),
                                 "recent_monthly": r2(recent_total / max(len(full), 1))})
            subs.sort(key=lambda x: -(x["recent_monthly"] or 0))
            saas_monthly = sum(x["recent_monthly"] or 0 for x in subs if x["category"] == "Software & SaaS")
            cloud_monthly = sum(x["recent_monthly"] or 0 for x in subs if x["category"] == "Cloud & Hosting")
            n_saas = sum(1 for x in subs if x["category"] == "Software & SaaS")
            if n_saas >= 3 and saas_monthly > 0:
                opportunities.append({
                    "title": f"Audit {n_saas} recurring software subscriptions",
                    "category": "Software & SaaS", "monthly_savings": r2(saas_monthly * SAAS_SAVINGS_ASSUMPTION),
                    "recurring": True, "estimate_basis": "assumed rate",
                    "basis": f"{fmt_money(saas_monthly, s)}/month of recurring SaaS; assumes "
                             f"{SAAS_SAVINGS_ASSUMPTION:.0%} is unused seats or overlapping tools (assumption)."})
            cloud_cat = next((c for c in fs["expense_categories"] if c["std_category"] == "Cloud & Hosting"), None)
            if cloud_monthly > 0 and cloud_cat and (cloud_cat["recent_change"] or 0) > (rev_change or 0):
                opportunities.append({
                    "title": "Rightsize cloud infrastructure",
                    "category": "Cloud & Hosting", "monthly_savings": r2(cloud_monthly * CLOUD_SAVINGS_ASSUMPTION),
                    "recurring": True, "estimate_basis": "assumed rate",
                    "basis": f"Cloud spend grew {fmt_pct(cloud_cat['recent_change'], 0, True)} vs revenue "
                             f"{fmt_pct(rev_change, 0, True)}; assumes {CLOUD_SAVINGS_ASSUMPTION:.0%} saving from "
                             "reserved capacity, rightsizing and idle-resource clean-up (assumption)."})

        # ---- 3. one-off recoveries from duplicate payments, net of refunds already received
        dups = [a for a in fs["anomalies"] if a.get("duplicate") and a["amount"] < 0]
        open_dups = [a for a in dups if not a["duplicate"].get("refunded")]
        refunded = [a for a in dups if a["duplicate"].get("refunded")]
        if open_dups:
            amt = -sum(a["amount"] for a in open_dups)
            note = (f" {len(refunded)} other duplicate(s) ({fmt_money(-sum(a['amount'] for a in refunded), s)}) "
                    "were already refunded and are not counted." if refunded else "")
            opportunities.append({"title": f"Recover {len(open_dups)} possible duplicate payment(s)",
                                  "category": "Various", "monthly_savings": 0.0, "one_off_recovery": r2(amt),
                                  "recurring": False, "estimate_basis": "measured",
                                  "refunded_duplicates": len(refunded),
                                  "basis": "Identical date/amount/description rows with no matching refund later "
                                           "in the ledger; confirm with the payee and request refunds." + note})
        opportunities.sort(key=lambda o: -((o.get("monthly_savings") or 0) * 12 + (o.get("one_off_recovery") or 0)))
        # one recurring saving per category, so overlapping ideas (e.g. benchmark gap + rightsizing on the same
        # cloud bill) are not double-counted; the larger estimate is kept
        seen, deduped = set(), []
        for o in opportunities:
            if o["recurring"] and o["category"] in seen:
                continue
            seen.add(o["category"]) if o["recurring"] else None
            deduped.append(o)
        opportunities = deduped

        # ---- 4. consolidated risk register
        risks = self._risks(ctx, fs, cf, fc)

        # ---- 5. savings scenario
        monthly_savings = sum(o["monthly_savings"] or 0 for o in opportunities if o["recurring"])
        net_burn = float(cf["burn"]["net_burn"])
        cash = float(cf["current_cash"])
        new_burn = max(0.0, net_burn - monthly_savings)
        new_runway = (cash / new_burn if new_burn > 0 else math.inf) if cash > 0 else 0.0
        scenario = {"monthly_savings": r2(monthly_savings), "annual_savings": r2(monthly_savings * 12),
                    "net_burn_before": r2(net_burn), "net_burn_after": r2(new_burn),
                    "runway_before": cf["burn"]["runway_months"],
                    "runway_after": r2(new_runway) if math.isfinite(new_runway) else math.inf,
                    "assumption_based": any(o.get("estimate_basis") in BENCHMARK_BASES
                                            for o in opportunities if o["recurring"] and o.get("monthly_savings"))}
        # the same scenario counting only savings measured from the data (the executive summary uses this one)
        measured = sum(o["monthly_savings"] or 0 for o in opportunities
                       if o["recurring"] and o.get("estimate_basis") not in BENCHMARK_BASES)
        m_burn = max(0.0, net_burn - measured)
        m_runway = (cash / m_burn if m_burn > 0 else math.inf) if cash > 0 else 0.0
        scenario["measured"] = {"monthly_savings": r2(measured), "net_burn_after": r2(m_burn),
                                "runway_after": r2(m_runway) if math.isfinite(m_runway) else math.inf,
                                "one_off_recoveries": r2(sum(o.get("one_off_recovery") or 0 for o in opportunities
                                                             if o.get("estimate_basis") not in BENCHMARK_BASES))}

        health = self._health(cf, fc, fs)
        recs = self._recommendations(ctx, fs, cf, fc, overspending, opportunities, risks, scenario, recent_rev)

        return {"health": health, "overspending": overspending, "cost_opportunities": opportunities,
                "recurring_vendors": subs[:20], "risks": risks, "savings_scenario": scenario,
                "improvements": self._improvements(ctx, fs, cf), "recommendations": recs}

    # ------------------------------------------------------------------
    def _health(self, cf, fc, fs) -> dict:
        runway = from_json_number(cf["burn"]["runway_months"])
        p_neg = fc["summary"]["probability_cash_negative_within_horizon"] or 0
        margin = fs["totals"]["cash"]["operating_margin"]     # health uses the cash view: survival needs cash
        reasons = []
        status = "Healthy"
        if cf["current_cash"] < 0 or (runway is not None and runway < 6) or p_neg > 0.5:
            status = "Critical"
        elif (runway is not None and runway < 12) or p_neg > 0.2 or (margin is not None and margin < 0):
            status = "Watch"
        reasons.append(f"runway {fmt_months(runway)}")
        reasons.append(f"{p_neg:.0%} modelled chance of running out of cash within the forecast horizon")
        reasons.append(f"operating margin {fmt_pct(margin)} on a cash basis")
        return {"status": status, "reasons": reasons,
                "rule": "Critical: negative cash, runway < 6 months or cash-out probability > 50%. Watch: runway < 12 "
                        "months, cash-out probability > 20% or loss-making on a cash basis. Otherwise Healthy."}

    def _risks(self, ctx, fs, cf, fc) -> list[dict]:
        risks = []
        for f in cf["shortage_flags"]:
            risks.append({"risk": f["issue"], "severity": f["severity"], "source": "Cash Flow Analyst",
                          "detail": f["detail"]})
        for r in fc["risks"]:
            risks.append({"risk": r["risk"], "severity": r["severity"], "source": "Forecasting",
                          "detail": r["explanation"]})
        cu = fs["customers"]
        top = cu.get("top_customer")
        if top and cu["top_share"] is not None and cu["top_share"] > 0.2:
            risks.append({"risk": "Revenue concentration", "severity": "high" if cu["top_share"] > 0.3 else "medium",
                          "source": "Financial Data Analyst",
                          "detail": f"Largest customer '{top['name']}' is {fmt_pct(cu['top_share'])} of revenue; "
                                    f"losing it would remove about "
                                    f"{fmt_money(top['total'] / max(fs['period']['months'], 1), ctx.sym)}/month."})
        cm = fs["totals"]["cash"]["operating_margin"]
        if cm is not None and cm < 0:
            other = (f" ({fmt_pct(fs['totals']['operating_margin'])} on the reporting basis: "
                     f"{fs['totals']['basis_label']})" if fs["totals"]["basis"] != "cash" else "")
            risks.append({"risk": "Operating losses", "severity": "high" if cm < -0.25 else "medium",
                          "source": "Financial Data Analyst",
                          "detail": f"Operating margin over the period is {fmt_pct(cm)} on a cash basis{other}."})
        rc = fs.get("receivables")
        if rc and rc.get("risk"):
            risks.append({"risk": "Overdue receivables", "severity": rc["risk"]["severity"],
                          "source": "Financial Data Analyst",
                          "detail": f"{fmt_money(rc['overdue_total'], ctx.sym)} of invoices are overdue = "
                                    f"{fmt_pct(rc['overdue_share_of_monthly_revenue'])} of monthly operating revenue "
                                    f"(threshold {fmt_pct(rc['overdue_risk_threshold'], 0)}); "
                                    f"{len(rc['stopped_paying'])} customer(s) have stopped paying"
                                    + (f" ({', '.join(r['party'] for r in rc['stopped_paying'][:3])})"
                                       if rc["stopped_paying"] else "") + "."
                                    + (f" Triggers fired: {', '.join(rc['risk']['triggers_fired'])} (of: "
                                       + ", ".join(t["trigger"] for t in rc["triggers"]) + ")."
                                       if rc["risk"].get("triggers_fired") else ""),
                          "triggers_fired": rc["risk"].get("triggers_fired", [])})
        pb = (rc or {}).get("payment_behaviour") or {}
        if pb.get("chronic_late_payers"):
            tied = pb["chronic_cash_tied_up"]
            risks.append({"risk": "Chronic late payers",
                          "severity": "medium" if tied >= self._materiality(ctx, fs) else "low",
                          "source": "Financial Data Analyst",
                          "detail": f"{len(pb['chronic_late_payers'])} customer(s) pay {pb['chronic_late_rule']}; "
                                    f"{fmt_money(tied, ctx.sym)} of cash would arrive earlier if they paid on the due "
                                    "date"
                                    + (f"; {', '.join(pb['also_stopped_paying'])} also stopped paying and "
                                       "is counted there, not here" if pb.get("also_stopped_paying") else "")
                                    + "."})
        if fs["anomalies"]:
            risks.append({"risk": "Unusual transactions", "severity": "low", "source": "Financial Data Analyst",
                          "detail": f"{len(fs['anomalies'])} flagged transaction(s) need review for errors, "
                                    "duplicates or unapproved spend."})
        dq = ctx.validation.data_quality_score
        if dq < 70:
            risks.append({"risk": "Data quality", "severity": "medium", "source": "Validation",
                          "detail": f"Data quality score {dq}/100 - conclusions carry extra uncertainty."})
        # de-duplicate by risk name, keeping the most severe
        best: dict[str, dict] = {}
        for r in risks:
            if r["risk"] not in best or PRIORITY_ORDER[r["severity"]] < PRIORITY_ORDER[best[r["risk"]]["severity"]]:
                best[r["risk"]] = r
        return sorted(best.values(), key=lambda r: PRIORITY_ORDER[r["severity"]])

    def _improvements(self, ctx, fs, cf) -> list[dict]:
        out = []
        rv = fs["trends"]["revenue"]
        if rv["recent_change"] is not None and rv["cmgr"] is not None and rv["recent_change"] < 3 * rv["cmgr"] - 0.05:
            out.append({"area": "Revenue momentum",
                        "detail": f"Last-3-month revenue change ({fmt_pct(rv['recent_change'], 0, True)}) is below "
                                  f"the longer-run pace ({fmt_pct(rv['cmgr'], 1, True)}/month compounded); review "
                                  "pipeline, pricing and churn."})
        m = cf["metrics"]
        if (m.get("operating_cf_volatility") or {}).get("volatile"):
            out.append({"area": "Cash predictability",
                        "detail": "Operating cash flow is volatile; move customers to monthly/annual prepaid billing "
                                  "and align large vendor payments with collection cycles."})
        if ctx.validation.classification_methods.get("direction-fallback", 0):
            out.append({"area": "Bookkeeping",
                        "detail": f"{ctx.validation.classification_methods['direction-fallback']} transactions had no "
                                  "recognisable category; a consistent chart of accounts would sharpen this analysis."})
        if cf["opening_cash_basis"].startswith("ASSUMED"):
            out.append({"area": "Cash visibility",
                        "detail": "No bank balance was supplied; add opening_cash to company_profile.json or include "
                                  "a running-balance column so runway is exact."})
        out.append({"area": "Financial cadence",
                    "detail": "Re-run this analysis monthly after closing the books and track burn, runway and "
                              "forecast accuracy (actual vs forecast) as standing KPIs."})
        return out

    @staticmethod
    def _materiality(ctx, fs) -> float:
        """Impact threshold: recommendation_materiality_share x average monthly operating expenses (cash, full
        months)."""
        full = [m["expenses_cash"] for m in fs["monthly"] if not m["partial"]] or [m["expenses_cash"]
                                                                                    for m in fs["monthly"]]
        return float(ctx.config.recommendation_materiality_share) * (float(np.mean(full)) if full else 0.0)

    def _recommendations(self, ctx, fs, cf, fc, overspending, opps, risks, scenario, recent_rev) -> list[dict]:
        s = ctx.sym
        recs = []
        risk_names = {r["risk"] for r in risks}
        cash_risks = sorted({r["risk"] for r in risks if r["source"] == "Cash Flow Analyst"}
                            | ({"Cash depletion", "Base-case cash-out", "Downside cash-out"} & risk_names))
        runway = from_json_number(cf["burn"]["runway_months"])
        net_burn = cf["burn"]["net_burn"]
        if net_burn > 0 and runway is not None and runway < 12:
            target = 18 * net_burn - cf["current_cash"]
            recs.append({"priority": "critical" if runway < 6 else "high",
                         "title": "Secure financing now",
                         "action": f"Start a raise or bridge for about {fmt_money(max(target, 0), s)} to reach 18 "
                                   "months of runway; fundraising typically takes 3-6 months.",
                         "rationale": f"Runway is {fmt_months(runway)} at a net burn of {fmt_money(net_burn, s)}/month.",
                         "impact": f"+{fmt_money(max(target, 0), s)} cash", "timeframe": "Start this month",
                         "impact_amount": max(target, 0), "impact_kind": "cash needed", "evidence": "measured",
                         "confidence_key": "financing", "linked_risks": cash_risks})
        elif net_burn > 0 and runway is not None and runway < 18:
            recs.append({"priority": "medium", "title": "Plan the next raise",
                         "action": "Prepare the fundraising plan and investor pipeline now so a raise can start with "
                                   "at least 9-12 months of cash remaining.",
                         "rationale": f"Runway is {fmt_months(runway)}; cash falls below the "
                                      f"{ctx.config.cash_buffer_months:g}-month safety buffer around "
                                      + (month_label(cf["projection_breaches"]["below_buffer"])
                                         if cf["projection_breaches"]["below_buffer"] else "the end of the runway") + ".",
                         "impact": "Avoids a forced raise on weak terms", "timeframe": "Next quarter",
                         "linked_risks": cash_risks})
        for o in opps[:4]:
            annual = (o.get("monthly_savings") or 0) * 12
            measured = o.get("estimate_basis") not in BENCHMARK_BASES
            recs.append({"priority": "high" if annual > 0.05 * 12 * max(net_burn, 1) else "medium",
                         "title": o["title"],
                         "action": _action_for(o),
                         "rationale": o["basis"],
                         "impact": (f"~{fmt_money(o['monthly_savings'], s)}/month ({fmt_money(annual, s)}/year)"
                                    if o["recurring"] else f"~{fmt_money(o.get('one_off_recovery'), s)} one-off"),
                         "timeframe": "30-60 days",
                         "benchmark_based": o.get("estimate_basis") in BENCHMARK_BASES,
                         "impact_amount": annual if o["recurring"] else (o.get("one_off_recovery") or 0.0),
                         "impact_kind": "annual saving" if o["recurring"] else "one-off recovery",
                         "evidence": "measured" if measured else "assumed",
                         "confidence_key": "duplicates" if measured else "assumed",
                         "linked_risks": ["Unusual transactions"] if not o["recurring"] else []})
        covered = {o["category"] for o in opps[:4]} | {o["std_category"] for o in opps[:4] if o.get("std_category")}
        for ov in [o for o in overspending if o["type"] == "accelerating spend"
                   and o["category"] not in covered and o.get("std_category") not in covered][:2]:
            recs.append({"priority": "medium", "title": f"Put a budget owner on {ov['category']}",
                         "action": f"Freeze discretionary {ov['category']} spend until ROI is shown; require approval "
                                   "above a set threshold.",
                         "rationale": ov["explanation"], "impact": f"Up to {fmt_money(ov['excess_monthly'], s)}/month",
                         "timeframe": "This quarter",
                         "impact_amount": max(ov["excess_monthly"] or 0, 0) * 12, "impact_kind": "annual saving",
                         "evidence": "measured", "confidence_key": "accelerating",
                         "linked_risks": ["Costs outgrowing revenue"]})
        payroll = next((o for o in overspending if o.get("std_category") == "Payroll"
                        and o["type"] == "above benchmark"), None)
        if payroll:
            recs.append({"priority": "high" if payroll["share_of_revenue"] > 0.9 else "medium",
                         "title": "Gate hiring on revenue milestones",
                         "action": "Pause non-critical hires and tie each new role to a revenue or efficiency "
                                   "milestone; review contractor vs employee mix.",
                         "rationale": payroll["explanation"],
                         "impact": "Slows burn growth; payroll is the largest cost", "timeframe": "Immediately",
                         "benchmark_based": True, "evidence": "assumed", "confidence_key": "assumed"})
        conc = next((r for r in risks if r["risk"] == "Revenue concentration"), None)
        if conc:
            top = fs["customers"]["top_customer"]
            recs.append({"priority": "high" if conc["severity"] == "high" else "medium",
                         "title": "Reduce customer concentration",
                         "action": "Lock in the top account with a multi-year contract and set a target that no "
                                   "single customer exceeds 20% of revenue.",
                         "rationale": conc["detail"], "impact": "Lower revenue risk", "timeframe": "2-3 quarters",
                         "impact_amount": top["total"] / max(fs["period"]["months"], 1) * 12,
                         "impact_kind": "annual revenue at risk", "evidence": "measured",
                         "confidence_key": "concentration", "linked_risks": ["Revenue concentration"]})
        be = fc["summary"]["breakeven_month_base"]
        # break-even uses the cash view: survival depends on cash, not on invoices issued
        recent_cash = [m["operating_profit_cash"] for m in fs["monthly"] if not m["partial"]][-3:]
        if fs["totals"]["cash"]["operating_profit"] < 0 or (recent_cash and np.mean(recent_cash) < 0):
            gap = max(0.0, -float(np.mean(recent_cash))) if recent_cash else 0.0
            recs.append({"priority": "high", "title": "Set a break-even plan",
                         "action": f"Close a monthly cash gap of about {fmt_money(gap, s)} through a mix of price "
                                   "increases, upsell, faster collection of overdue invoices and the savings above.",
                         "rationale": f"Last-3-month average operating cash loss is {fmt_money(gap, s)}/month "
                                      "(cash basis); base forecast "
                                      + (f"reaches break-even in {month_label(be)}." if be else
                                         "does not reach break-even within the horizon."),
                         "impact": "Path to self-sufficiency", "timeframe": "6-12 months",
                         "impact_amount": gap * 12, "impact_kind": "target: annual cash gap to close",
                         "evidence": "target", "confidence_key": "break_even",
                         "linked_risks": ["Operating losses", "No path to profitability in horizon"]})
        rc = fs.get("receivables")
        if rc and rc.get("risk"):
            stopped_amt = sum(r["overdue"] for r in rc["stopped_paying"])
            open_amt = max(rc["overdue_total"] - stopped_amt, 0.0)
            c_open, c_stop = CONFIDENCE["collect_open"][0], CONFIDENCE["collect_stopped"][0]
            conf = (c_open * open_amt + c_stop * stopped_amt) / rc["overdue_total"] if rc["overdue_total"] else 0.0
            recs.append({"priority": "high" if rc["risk"]["severity"] == "high" else "medium",
                         "title": "Collect overdue invoices",
                         "action": "Chase the top overdue customers this week, pause service for accounts that have "
                                   "stopped paying, and move new customers to auto-debit or advance billing.",
                         "rationale": f"{fmt_money(rc['overdue_total'], s)} is overdue "
                                      f"({fmt_pct(rc['overdue_share_of_monthly_revenue'])} of monthly revenue); "
                                      f"{len(rc['stopped_paying'])} customer(s) have stopped paying; average "
                                      f"{rc['collection']['average_days_to_collect']} days to collect. Receivables "
                                      f"triggers fired: {', '.join(rc['risk'].get('triggers_fired') or ['share of revenue'])}.",
                         "impact": f"Up to {fmt_money(rc['overdue_total'], s)} cash", "timeframe": "30 days",
                         "impact_amount": rc["overdue_total"], "impact_kind": "one-off cash", "evidence": "measured",
                         "confidence": round(conf, 2),
                         "confidence_basis": f"{c_open:.0%} on {fmt_money(open_amt, s)} owed by customers still "
                                             f"paying, {c_stop:.0%} on {fmt_money(stopped_amt, s)} owed by customers "
                                             "who have stopped paying (amount-weighted)",
                         "linked_risks": ["Overdue receivables"]})
        pb = (rc or {}).get("payment_behaviour") or {}
        if pb.get("chronic_late_payers") and pb["chronic_cash_tied_up"] > 0:
            names = ", ".join(r["party"] for r in pb["chronic_late_payers"] if r["cash_tied_up"] > 0)
            recs.append({"priority": "medium", "title": "Put chronic late payers on firmer terms",
                         "action": "Move these customers to auto-debit, advance billing or a late-payment fee, and "
                                   f"review credit limits: {names}.",
                         "rationale": f"{len(pb['chronic_late_payers'])} customer(s) pay {pb['chronic_late_rule']}.",
                         "impact": f"~{fmt_money(pb['chronic_cash_tied_up'], s)} cash brought forward",
                         "timeframe": "This quarter",
                         "impact_amount": pb["chronic_cash_tied_up"], "impact_kind": "cash brought forward",
                         "evidence": "measured", "confidence_key": "late_payers",
                         "linked_risks": ["Chronic late payers", "Overdue receivables"]})
        # recommendations whose impact rests on assumed benchmarks or assumed saving rates are capped at MEDIUM
        for r in recs:
            r.setdefault("benchmark_based", False)
            if r["benchmark_based"]:
                if PRIORITY_ORDER[r["priority"]] < PRIORITY_ORDER["medium"]:
                    r["priority_before_cap"] = r["priority"]
                    r["priority"] = "medium"
                r["title"] += " (benchmark-based)"
                r["rationale"] += (" Impact estimated from an assumed benchmark or saving rate, not measured from "
                                   "this company's data; validate before acting.")
        if net_burn == 0 and cf["current_cash"] > 0:
            recs.append({"priority": "medium", "title": "Deploy surplus cash deliberately",
                         "action": "Keep the safety buffer in a high-yield account and invest the surplus in the "
                                   "highest-ROI growth channel.",
                         "rationale": f"The business is cash-generative with {fmt_money(cf['current_cash'], s)} on hand.",
                         "impact": "Growth / yield", "timeframe": "This quarter"})
        if fs["anomalies"]:
            recs.append({"priority": "low", "title": "Review flagged transactions",
                         "action": f"Have finance review the {len(fs['anomalies'])} flagged items and tighten approval "
                                   "rules for one-off payments.",
                         "rationale": "See Unusual Transactions in the financial summary.", "impact": "Control",
                         "timeframe": "2 weeks", "linked_risks": ["Unusual transactions"]})
        recs.append({"priority": "low", "title": "Institutionalise monthly reporting",
                     "action": "Close the books monthly, re-run the Virtual CFO and compare forecast vs actual.",
                     "rationale": "Forecast confidence is " + fc["methodology"]["confidence"]["level"] + "; more "
                                  "history and regular tracking improve it.",
                     "impact": "Decision quality", "timeframe": "Ongoing"})
        self._score(recs, risks, self._materiality(ctx, fs), s)
        # rank: priority, then evidence-based impact x confidence, then measured before benchmark-based
        recs.sort(key=lambda r: (PRIORITY_ORDER[r["priority"]], -r["score"], r["benchmark_based"]))
        for i, r in enumerate(recs, 1):
            r["rank"] = i
        return recs

    @staticmethod
    def _score(recs: list[dict], risks: list[dict], threshold: float, s: str) -> None:
        """Score = evidence-based impact x confidence (assumption-based impacts and targets score 0). An evidence-based
        recommendation linked to a HIGH / MEDIUM (or critical) risk that has fired is at least HIGH when its
        evidence-based impact is above the materiality threshold."""
        sev = {r["risk"]: r["severity"] for r in risks}
        for r in recs:
            r.setdefault("benchmark_based", False)
            r.setdefault("evidence", "none")
            r.setdefault("impact_amount", None)
            r.setdefault("impact_kind", None)
            r["linked_risks"] = [x for x in r.get("linked_risks", []) if x in sev]
            key = r.pop("confidence_key", None)
            if "confidence" not in r:
                r["confidence"], r["confidence_basis"] = CONFIDENCE[key] if key else (0.0, "no measurable impact")
            amt = float(r["impact_amount"] or 0.0)
            r["evidence_impact"] = r2(amt if r["evidence"] == "measured" else 0.0)
            r["assumed_impact"] = r2(amt) if r["evidence"] == "assumed" and amt else None
            r["target_amount"] = r2(amt) if r["evidence"] == "target" and amt else None
            r["impact_amount"] = r2(amt) if r["impact_amount"] is not None else None
            r["score"] = r2(r["evidence_impact"] * r["confidence"])
            fired = [x for x in r["linked_risks"] if sev[x] in FIRED_SEVERITIES]
            r["fired_risks"] = fired
            if (r["evidence"] == "measured" and fired and r["evidence_impact"] > threshold
                    and PRIORITY_ORDER[r["priority"]] > PRIORITY_ORDER["high"]):
                r["priority_before_rule"] = r["priority"]
                r["priority"] = "high"
                r["priority_reason"] = (f"raised to HIGH: evidence-based impact {fmt_money(r['evidence_impact'], s)} "
                                        f"is above the materiality threshold {fmt_money(threshold, s)} and it "
                                        f"addresses fired risk(s): {', '.join(f'{x} ({sev[x]})' for x in fired)}")
        for r in recs:
            r["materiality_threshold"] = r2(threshold)

    def verify(self, d: dict, ctx: PipelineContext) -> list[Check]:
        sc = d["savings_scenario"]
        recomputed = sum(o["monthly_savings"] or 0 for o in d["cost_opportunities"] if o["recurring"])
        return [
            self.check_close("savings scenario sums opportunities", sc["monthly_savings"], recomputed, tol=0.05),
            self.check_true("net burn after savings is not above before",
                            sc["net_burn_after"] <= sc["net_burn_before"] + 0.01),
            self.check_true("every recommendation has a rationale",
                            all(r.get("rationale") for r in d["recommendations"])),
            self.check_true("savings estimates are non-negative",
                            all((o["monthly_savings"] or 0) >= 0 for o in d["cost_opportunities"])),
            self.check_true("recommendations rank by priority, then evidence-based impact x confidence",
                            all((PRIORITY_ORDER[a["priority"]], -a["score"]) <= (PRIORITY_ORDER[b["priority"]], -b["score"])
                                for a, b in zip(d["recommendations"], d["recommendations"][1:]))),
            self.check_true("score = evidence-based impact x confidence; assumed impacts score 0",
                            all(abs(r["score"] - (r["evidence_impact"] or 0) * r["confidence"]) < 0.05
                                and (r["evidence"] == "measured" or not r["evidence_impact"])
                                for r in d["recommendations"])),
            self.check_true("material evidence-based recommendations tied to a fired risk are at least HIGH",
                            all(PRIORITY_ORDER[r["priority"]] <= PRIORITY_ORDER["high"]
                                for r in d["recommendations"] if r["evidence"] == "measured" and r["fired_risks"]
                                and (r["evidence_impact"] or 0) > r["materiality_threshold"])),
            self.check_true("benchmark-based recommendations are at most MEDIUM and labelled",
                            all(PRIORITY_ORDER[r["priority"]] >= PRIORITY_ORDER["medium"]
                                and "(benchmark-based)" in r["title"]
                                for r in d["recommendations"] if r.get("benchmark_based"))),
        ]

    @staticmethod
    def render_ranking(recs: list[dict], s: str) -> list[str]:
        """Ranking table: priority, then evidence-based impact x confidence; shared with the CFO report."""
        thr = recs[0]["materiality_threshold"] if recs else 0
        return [f"Ranked by priority, then score = evidence-based impact x confidence. Assumption-based impacts score "
                f"0 (shown separately), and so do targets (a gap to close, not a measured saving). An evidence-based recommendation tied to a fired HIGH / MEDIUM risk is at "
                f"least HIGH when its impact exceeds the materiality threshold of {fmt_money(thr, s)}.", "",
                md_table(["#", "Priority", "Recommendation", "Evidence-based impact", "Confidence", "Score",
                          "Assumed impact / target", "Fired risks"],
                         [(r["rank"], r["priority"].upper(), r["title"],
                           (fmt_money(r["evidence_impact"], s) + (f" ({r['impact_kind']})" if r["impact_kind"] else ""))
                           if r["evidence_impact"] else "-",
                           f"{r['confidence']:.2f}" if r["evidence_impact"] else "-",
                           fmt_money(r["score"], s) if r["score"] else "-",
                           fmt_money(r["assumed_impact"], s) + " (assumed)" if r.get("assumed_impact")
                           else f"{fmt_money(r['target_amount'], s)} (target, not a measured impact)"
                           if r.get("target_amount") else "-",
                           ", ".join(r["fired_risks"]) or "-") for r in recs], "rllrrrrl")]

    def render(self, d: dict, ctx: PipelineContext) -> str:
        s = ctx.sym
        sc = d["savings_scenario"]
        L = [f"# Financial Strategy - {ctx.config.company_name}", "",
             f"*Agent 4: {self.name} | Built from the outputs of Agents 1-3 | Savings figures are estimates; the "
             "assumption behind each is stated.*", "",
             f"## Financial health: **{d['health']['status']}**", "",
             "; ".join(d["health"]["reasons"]).capitalize() + ".", "", f"*Rule:* {d['health']['rule']}", "",
             "## Areas of overspending", ""]
        if d["overspending"]:
            L.append(md_table(["Category", "Signal", "Recent / month", "Detail"],
                              [(o["category"], o["type"], fmt_money(o["recent_monthly"], s), o["explanation"])
                               for o in d["overspending"]], "llrl"))
        else:
            L.append("No category is above its reference share of revenue or growing much faster than revenue.")
        L += ["", "## Cost optimisation opportunities", ""]
        if d["cost_opportunities"]:
            L.append(md_table(["Opportunity", "Est. saving / month", "Basis"],
                              [(o["title"], fmt_money(o["monthly_savings"], s) if o["recurring"]
                                else f"{fmt_money(o.get('one_off_recovery'), s)} one-off", o["basis"])
                               for o in d["cost_opportunities"]], "lrl"))
            L += ["", f"**If implemented:** recurring savings of {fmt_money(sc['monthly_savings'], s)}/month "
                      f"({fmt_money(sc['annual_savings'], s)}/year) would change net burn from "
                      f"{fmt_money(sc['net_burn_before'], s)} to {fmt_money(sc['net_burn_after'], s)} and runway from "
                      f"{fmt_months(from_json_number(sc['runway_before']))} to "
                      f"{fmt_months(from_json_number(sc['runway_after']))}."]
        else:
            L.append("No specific cost opportunities identified from the data.")
        if d["recurring_vendors"]:
            L += ["", "### Recurring software & cloud vendors", "",
                  md_table(["Vendor", "Category", "Months billed", "Recent avg / month"],
                           [(v["vendor"], v["category"], v["months_billed"], fmt_money(v["recent_monthly"], s))
                            for v in d["recurring_vendors"]], "llrr")]
        L += ["", "## Risk register", "",
              md_table(["Severity", "Risk", "Detail", "Raised by"],
                       [(r["severity"].upper(), r["risk"], r["detail"], r["source"]) for r in d["risks"]], "llll")
              if d["risks"] else "No material risks identified.",
              "", "## Potential improvements", ""]
        L += [f"- **{i['area']}:** {i['detail']}" for i in d["improvements"]]
        L += ["", "## Actionable recommendations", "",
              *self.render_ranking(d["recommendations"], s), ""]
        for r in d["recommendations"]:
            L += [f"{r['rank']}. **[{r['priority'].upper()}] {r['title']}** - {r['action']}",
                  f"   - *Why:* {r['rationale']}", f"   - *Expected impact:* {r['impact']} | *When:* {r['timeframe']}"]
            if r.get("priority_reason"):
                L.append(f"   - *Priority:* {r['priority_reason']}.")
        L += ["", "## Assumptions", "",
              f"- Reference spend ceilings (share of revenue): "
              + ", ".join(f"{k} {v:.0%}" for k, v in ctx.config.benchmarks.items())
              + ". These are rough heuristics for venture-stage companies; override them in company_profile.json.",
              f"- SaaS audit saving {SAAS_SAVINGS_ASSUMPTION:.0%}, cloud rightsizing {CLOUD_SAVINGS_ASSUMPTION:.0%}, "
              f"benchmark gap closure {OVERSPEND_CLOSE_ASSUMPTION:.0%}.", ""]
        return "\n".join(L)
