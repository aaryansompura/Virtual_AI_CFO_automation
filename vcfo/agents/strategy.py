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
from ..utils import first_upper, fmt_money, fmt_months, fmt_pct, from_json_number, md_table, month_label, r2, safe_div
from .base import Agent, Check, PipelineContext
from .cash_flow import LIMIT_WARNING, CashFlowAnalystAgent

PRIORITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
SAAS_SAVINGS_ASSUMPTION = 0.15      # share of recurring software spend typically recoverable by an audit
CLOUD_SAVINGS_ASSUMPTION = 0.20     # rightsizing / reserved capacity on cloud spend
OVERSPEND_CLOSE_ASSUMPTION = 0.50   # share of the gap to benchmark assumed closable in 1-2 quarters
# cost types that follow sales or the law: a "freeze the budget" action makes no sense for them
NOT_DISCRETIONARY = {"Cost of Revenue", "Taxes", "Payroll", "Selling Fees", "Bank & Payment Fees"}
CONCENTRATION_LIMIT = 0.20          # one customer above this share of revenue is a concentration risk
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
    "receivable_days": (0.6, "measured excess over the usual days; customers may not all return to it"),
    "stock_days": (0.5, "measured excess over the usual days; some of the stock may sell only at a discount"),
    "payable_days": (0.7, "measured from unpaid bills; the plan needs the suppliers' agreement"),
    "concentration": (0.25, "revenue at risk from one customer, not a gain"),
    "assumed": (0.3, "impact rests on an assumed benchmark or saving rate"),
}


CROSS_TITLES = {"overpaid_bills": "Recover supplier overpayments", "short_settlements": "Claim the payout shortfall",
                "paid_after_exit": "Stop and recover pay to leavers", "pay_above_master": "Update the employee file",
                "split_payments": "Investigate the split payments", "margin_outlier": "Explain the gross margin fall",
                "bounced_payments": "Follow up the bounced payments", "late_statutory": "Pay statutory dues on time",
                "missed_instalments": "Check the missing loan instalments",
                "summary_mismatch": "Correct the management report"}


# working-capital levels outside their normal range that are a risk, and what the money outside it means
WORKING_CAPITAL_RISKS = {("receivable", "above"): "more than usual is waiting with customers",
                         ("stock", "above"): "more than usual is tied up in stock",
                         ("stock", "below"): "less stock than usual is held, so orders may go unfilled",
                         ("payable", "above"): "more than usual is owed to suppliers"}


def _vendor(desc: str) -> str:
    d = re.sub(r"\b[\w-]*\d[\w-]*\b", " ", str(desc).lower())
    d = re.sub(r"[^a-z& ]", " ", d)
    words = [w for w in d.split() if w not in {"inc", "llc", "ltd", "payment", "invoice", "subscription",
                                                  "monthly", "annual", "charge", "bill", "the", "com", "www"}]
    return " ".join(words[:3]).title() or "Unknown"


def _action_for(o: dict, subs: list[dict], s: str) -> str:
    """What to do about a cost opportunity, naming the vendors or payments of this run that it concerns."""
    if not o["recurring"]:
        return "Confirm with the payee and ask for the money back: " + "; ".join(o.get("items") or []) + "."
    mine = [x for x in subs if x["category"] == o["category"] and x["recent_monthly"]]
    if mine:
        return ("Go through the largest first and cancel or resize what is not used: "
                + ", ".join(f"{x['vendor']} ({fmt_money(x['recent_monthly'], s)}/month)" for x in mine[:4]) + ".")
    return f"Set a monthly limit for {o['category']} and check each payment against it."


def _drop_action(x: dict) -> str:
    """What to look into after a revenue drop, from what the data shows moved."""
    steps = []
    dip = x.get("dip")
    if dip:
        steps.append(f"find out what changed on {x['name']} between {dip['from']} and {dip['to']}"
                     + (f", when weekly orders went from about {dip['orders_before']} to {dip['orders_lowest']}"
                        if dip.get("orders_before") else ""))
    gone = [c["customer"] for c in x["churned"] if not c["resumed"]]
    if gone:
        steps.append(f"ask the customers who stopped buying why: {', '.join(gone[:4])}")
    if x["contracted"] and not dip:
        steps.append(f"speak to the customers who bought less: {', '.join(c['customer'] for c in x['contracted'][:3])}")
    return _sentence("; ".join(steps) or f"compare orders, prices and customers in {month_label(x['month'])} with "
                                         f"{month_label(x['previous_month'])}")


def _sentence(text: str) -> str:
    """First letter in capitals, the rest untouched (str.capitalize would turn "11.6 L" into "11.6 l")."""
    return first_upper(text) + "."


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
            if c["std_category"] == "Cost of Revenue" and (fs.get("pnl") or {}).get("cost_of_goods"):
                bench = None                        # gross margin is measured from stock counts; no generic ceiling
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
            if ch is not None and ch > hurdle and c.get("seasonal"):
                continue                            # it rose as steeply in the same months last year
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
                                  "items": [f"{a['description'][:48]}, {a['date']}, {fmt_money(-a['amount'], s)}" for a in open_dups[:5]],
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
        widest = CashFlowAnalystAgent.by_width(cf["burn"]["views"])[-1]
        net_burn = float(widest["net_burn"])
        cash = float(cf["funding"]["available_funds"])      # cash plus unused overdraft
        new_burn = max(0.0, net_burn - monthly_savings)
        new_runway = (cash / new_burn if new_burn > 0 else math.inf) if cash > 0 else 0.0
        scenario = {"monthly_savings": r2(monthly_savings), "annual_savings": r2(monthly_savings * 12),
                    "net_burn_before": r2(net_burn), "net_burn_after": r2(new_burn),
                    "runway_before": widest["runway_months"],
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
        recs = self._recommendations(ctx, fs, cf, fc, overspending, opportunities, risks, scenario, recent_rev, subs)

        return {"health": health, "overspending": overspending, "cost_opportunities": opportunities,
                "recurring_vendors": subs[:20], "risks": risks, "savings_scenario": scenario,
                "improvements": self._improvements(ctx, fs, cf), "recommendations": recs}

    # ------------------------------------------------------------------
    def _health(self, cf, fc, fs) -> dict:
        runway, basis = from_json_number(cf["burn"]["runway_months"]), ""
        fin = cf["burn"]["views"].get("after_financing")
        if fin and from_json_number(fin["runway_months"]) < runway:
            runway, basis = from_json_number(fin["runway_months"]), " after financing payments"
        p_neg = fc["summary"]["probability_cash_negative_within_horizon"] or 0
        margin = fs["totals"]["cash"]["operating_margin"]     # health uses the cash view: survival needs cash
        reasons = []
        status = "Healthy"
        fund = cf["funding"]
        limit, used = fund["credit_limit"], fund["peak_utilisation"] or 0
        if fund["available_funds"] < 0 or used > 1 or (runway is not None and runway < 6) or p_neg > 0.5:
            status = "Critical"
        elif (runway is not None and runway < 12) or p_neg > 0.2 or used >= LIMIT_WARNING or (margin is not None and margin < 0):
            status = "Watch"
        reasons.append(f"runway {fmt_months(runway)}{basis}")
        reasons.append(f"{p_neg:.0%} modelled chance of {'going beyond the overdraft limit' if limit else 'running out of cash'} "
                       "within the forecast horizon" + self._delay_note(fc))
        if limit:
            reasons.append(f"up to {fmt_pct(used, 0)} of the overdraft used in the period "
                           f"({fmt_pct(fund['current_utilisation'], 0)} now)")
        reasons.append(f"operating margin {fmt_pct(margin)} on a cash basis")
        return {"status": status, "reasons": reasons,
                "rule": (f"Critical: cash {'beyond the overdraft limit' if limit else 'below zero'}, runway < 6 months or "
                         "cash-out probability > 50%. Watch: runway < 12 months, cash-out probability > 20%, "
                         + (f"{LIMIT_WARNING:.0%}+ of the overdraft used " if limit else "")
                         + "or loss-making on a cash basis. Otherwise Healthy.")}

    @staticmethod
    def _delay_note(fc) -> str:
        p = (fc.get("cash_plan") or {}).get("probability_beyond_limit_usual_supplier_delay")
        return "" if p is None else f" if bills are paid when due, {p:.0%} at the present supplier delay"

    def _risks(self, ctx, fs, cf, fc) -> list[dict]:
        risks = []
        for f in cf["shortage_flags"]:
            risks.append({"risk": f["issue"], "severity": f["severity"], "source": "Cash Flow Analyst",
                          "detail": f["detail"]})
        for r in fc["risks"]:
            risks.append({"risk": r["risk"], "severity": r["severity"], "source": "Forecasting",
                          "detail": r["explanation"]})
        owed = ((fc.get("cash_plan") or {}).get("facts") or {}).get("payables") or {}
        now, before = owed.get("days_late_last_6_months"), owed.get("days_late_before")
        if now is not None and now - before >= 7:
            risks.append({"risk": "Suppliers are being paid later", "severity": "high" if now >= 30 else "medium",
                          "source": "Forecasting",
                          "detail": f"Bills paid in the last 6 months were a median {now:.0f} days late, against {before:.0f} "
                                    f"days before that; {fmt_money(owed['overdue'], ctx.sym)}{ctx.incl} is overdue now. The delay is "
                                    "holding cash up and will reverse if suppliers stop accepting it."})
        cu = fs["customers"]
        top = cu.get("top_customer")
        if top and cu["top_share"] is not None and cu["top_share"] > CONCENTRATION_LIMIT:
            risks.append({"risk": "Revenue concentration", "severity": "high" if cu["top_share"] > 0.3 else "medium",
                          "source": "Financial Data Analyst",
                          "detail": f"Largest customer '{top['name']}' is {fmt_pct(cu['top_share'])} of revenue; "
                                    f"losing it would remove about "
                                    f"{fmt_money(top['total'] / max(fs['period']['months'], 1), ctx.sym)}/month{ctx.rep}."})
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
                          "detail": f"{fmt_money(rc['overdue_total'], ctx.sym)}{ctx.incl} of invoices are overdue = "
                                    f"{fmt_pct(rc['overdue_share_of_monthly_revenue'])} of {rc['monthly_revenue_label']} "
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
                                    f"{fmt_money(tied, ctx.sym)}{ctx.incl} of cash would arrive earlier if they paid on the due "
                                    "date"
                                    + (f"; {', '.join(pb['also_stopped_paying'])} also stopped paying and "
                                       "is counted there, not here" if pb.get("also_stopped_paying") else "")
                                    + "."})
        for x in fs.get("revenue_drops") or []:
            risks.append({"risk": f"Revenue drop: {x['name']} {month_label(x['month'])}",
                          "severity": "medium" if x["recovered"] and x["severity"] == "high" else
                                      "low" if x["recovered"] else x["severity"],
                          "source": "Financial Data Analyst",
                          "detail": f"{fmt_money(x['shortfall'], ctx.sym)}{ctx.rep} below its usual level "
                                    f"({fmt_pct(x['change_pct'], 0, True)} on the month before); "
                                    + (f"back to normal by {month_label(x['recovered'])}" if x["recovered"]
                                       else "not recovered yet") + f". {_sentence(x['explanation'])}"})
        for x in fs.get("cross_checks") or []:
            risks.append({"risk": x["title"], "severity": x["severity"], "source": "Cross-file checks",
                          "detail": x["detail"]})
        pay = fs.get("payables")
        if pay and pay["overdue_total"] > self._materiality(ctx, fs):
            avail = cf["funding"]["available_funds"]
            risks.append({"risk": "Overdue supplier bills",
                          "severity": "high" if pay["overdue_total"] > max(avail, 0) else "medium",
                          "source": "Financial Data Analyst",
                          "detail": f"{fmt_money(pay['overdue_total'], ctx.sym)}{ctx.incl} of supplier bills are past due, against "
                                    f"{fmt_money(avail, ctx.sym)} of available funds. Largest: "
                                    + ", ".join(f"{r['party']} {fmt_money(r['overdue'], ctx.sym)}"
                                                for r in pay["top_overdue"][:3]) + "."})
        tol = ctx.config.working_capital_tolerance
        for x in fs.get("working_capital") or []:
            if (x["metric"], x["state"]) in WORKING_CAPITAL_RISKS:
                risks.append({"risk": f"{x['metric'].capitalize()} days {x['state']} normal",
                              "severity": "high" if x["change"] is not None and abs(x["change"]) >= 2 * tol else "medium",
                              "source": "Financial Data Analyst",
                              "detail": f"{x['days']:.0f} days of {x['of']} in {month_label(x['month'])}, against "
                                        f"{x['usual_days']:.0f} in {x['compared_with']} (normal range "
                                        f"{x['normal_range'][0]:.0f} to {x['normal_range'][1]:.0f}). "
                                        f"{fmt_money(x['amount_outside_usual'], ctx.sym)}{x['tax']} "
                                        f"{WORKING_CAPITAL_RISKS[x['metric'], x['state']]}."})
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
        ly = rv.get("same_period_last_year")
        if ly and ly["change"] < 0:
            out.append({"area": "Revenue momentum",
                        "detail": f"The last 3 months are {fmt_pct(ly['change'], 0, True)} on the same months last year; "
                                  "review pipeline, pricing and churn."})
        elif not ly and rv["recent_change"] is not None and rv["cmgr"] is not None and rv["recent_change"] < 3 * rv["cmgr"] - 0.05:
            out.append({"area": "Revenue momentum",
                        "detail": f"Last-3-month revenue change ({fmt_pct(rv['recent_change'], 0, True)}) is below "
                                  f"the longer-run pace ({fmt_pct(rv['cmgr'], 1, True)}/month compounded); review "
                                  "pipeline, pricing and churn."})
        m = cf["metrics"]
        if (m.get("operating_cf_volatility") or {}).get("volatile"):
            out.append({"area": "Cash predictability",
                        "detail": f"Net cash flow ranged from {fmt_money(m['worst_month']['net'], ctx.sym)} in "
                                  f"{month_label(m['worst_month']['month'])} to {fmt_money(m['best_month']['net'], ctx.sym)} in "
                                  f"{month_label(m['best_month']['month'])}; time large supplier payments to the months in "
                                  "which customers pay."})
        unl = int((ctx.transactions["classified_by"] == "direction-fallback").sum())
        if unl:
            sug = ((fs.get("pnl") or {}).get("unlabelled") or {}).get("suggestions") or []
            out.append({"area": "Bookkeeping",
                        "detail": f"{unl} transactions have no recognisable category"
                                  + (f"; a clear label exists for {len(sug)} of them (output/data/documents.json) and "
                                     "only needs confirming" if sug else
                                     "; a consistent chart of accounts would sharpen this analysis") + "."})
        if cf["opening_cash_basis"].startswith("ASSUMED"):
            out.append({"area": "Cash visibility",
                        "detail": "No bank balance was supplied; add opening_cash to company_profile.json or include "
                                  "a running-balance column so runway is exact."})
        return out

    @staticmethod
    def _materiality(ctx, fs) -> float:
        """Impact threshold: recommendation_materiality_share x average monthly operating expenses (cash, full
        months)."""
        full = [m["expenses_cash"] for m in fs["monthly"] if not m["partial"]] or [m["expenses_cash"]
                                                                                    for m in fs["monthly"]]
        return float(ctx.config.recommendation_materiality_share) * (float(np.mean(full)) if full else 0.0)

    def _recommendations(self, ctx, fs, cf, fc, overspending, opps, risks, scenario, recent_rev, subs=()) -> list[dict]:
        s = ctx.sym
        recs = []
        risk_names = {r["risk"] for r in risks}
        cash_risks = sorted({r["risk"] for r in risks if r["source"] == "Cash Flow Analyst"}
                            | ({"Cash depletion", "Base-case cash-out", "Downside cash-out"} & risk_names))
        widest = CashFlowAnalystAgent.by_width(cf["burn"]["views"])[-1]     # includes loan and owner payments
        runway, net_burn = from_json_number(widest["runway_months"]), widest["net_burn"]
        plan = fc.get("cash_plan")
        low = plan["lowest_if_bills_paid_when_due"] if plan else None
        if low and low["beyond_limit"] > 0:            # sized on dated commitments, not on the average burn
            late, owed = plan["lowest_at_usual_supplier_delay"], plan["facts"].get("payables") or {}
            recs.append({"priority": "critical", "title": f"Cover the {month_label(low['month'])} cash shortfall",
                         "action": f"Agree dated instalments with suppliers for the {fmt_money(owed.get('overdue', 0), s)}{ctx.incl} already "
                                   f"overdue, or arrange {fmt_money(low['beyond_limit'], s)} of extra limit or owner funds, "
                                   "before paying the backlog.",
                         "rationale": f"If every supplier bill is paid when due, cash falls to {fmt_money(low['cash'], s)} in "
                                      f"{month_label(low['month'])}, {fmt_money(low['beyond_limit'], s)} past what is available."
                                      + (f" At the present payment delay the lowest month-end is {fmt_money(late['cash'], s)} in "
                                         f"{month_label(late['month'])}" + (", also past the limit." if late["beyond_limit"] else
                                                                            ", inside the limit.") if late else ""),
                         "impact": f"Covers {fmt_money(low['beyond_limit'], s)}", "timeframe": "This week",
                         "impact_amount": low["beyond_limit"], "impact_kind": "cash needed", "evidence": "measured",
                         "confidence_key": "financing", "linked_risks": cash_risks})
        elif net_burn > 0 and runway is not None and runway < 12:
            target = 18 * net_burn - cf["funding"]["available_funds"]
            recs.append({"priority": "critical" if runway < 6 else "high",
                         "title": "Secure financing now",
                         "action": f"Start a raise or bridge for about {fmt_money(max(target, 0), s)} to reach 18 "
                                   "months of runway."
                                   + (f" At this burn the cash is gone in {month_label(widest['cash_zero_month'])}."
                                      if widest["cash_zero_month"] else ""),
                         "rationale": f"Runway is {fmt_months(runway)} at a net burn of {fmt_money(net_burn, s)}/month.",
                         "impact": f"+{fmt_money(max(target, 0), s)} cash", "timeframe": "Start this month",
                         "impact_amount": max(target, 0), "impact_kind": "cash needed", "evidence": "measured",
                         "confidence_key": "financing", "linked_risks": cash_risks})
        elif net_burn > 0 and runway is not None and runway < 18:
            recs.append({"priority": "medium", "title": "Plan the next raise",
                         "action": "Start while the runway is still above 12 months; at this burn that is until "
                                   f"{month_label(ctx.months[-1] + max(int(runway - 12), 0))}.",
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
                         "action": _action_for(o, subs, s),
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
                   and o.get("std_category") not in NOT_DISCRETIONARY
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
                         "title": "Hold new hires until revenue catches up",
                         "action": "Hold new roles until monthly revenue reaches "
                                   f"{fmt_money(payroll['recent_monthly'] / payroll['benchmark'], s)}, the level at which "
                                   f"today's payroll is {fmt_pct(payroll['benchmark'], 0)} of revenue.",
                         "rationale": payroll["explanation"],
                         "impact": f"{fmt_money(payroll['excess_monthly'], s)}/month above the reference level",
                         "timeframe": "Immediately",
                         "benchmark_based": True, "evidence": "assumed", "confidence_key": "assumed"})
        conc = next((r for r in risks if r["risk"] == "Revenue concentration"), None)
        if conc:
            top = fs["customers"]["top_customer"]
            recs.append({"priority": "high" if conc["severity"] == "high" else "medium",
                         "title": "Reduce customer concentration",
                         "action": f"Agree a longer contract with {top['name']}, and grow the other customers until it is below "
                                   f"{fmt_pct(CONCENTRATION_LIMIT, 0)} of revenue (now {fmt_pct(fs['customers']['top_share'])}).",
                         "rationale": conc["detail"],
                         "impact": f"{fmt_money(top['total'] / max(fs['period']['months'], 1) * 12, s)} a year{ctx.rep} depends on it", "timeframe": "2-3 quarters",
                         "impact_amount": top["total"] / max(fs["period"]["months"], 1) * 12,
                         "impact_kind": "annual revenue at risk", "evidence": "measured",
                         "confidence_key": "concentration", "linked_risks": ["Revenue concentration"]})
        be = fc["summary"]["breakeven_month_base"]
        # break-even uses the cash view: survival depends on cash, not on invoices issued
        recent_cash = [m["operating_profit_cash"] for m in fs["monthly"] if not m["partial"]][-3:]
        small = MATERIALITY * float(np.mean([m["expenses_cash"] for m in fs["monthly"]]))
        if fs["totals"]["cash"]["operating_profit"] < 0 or (recent_cash and np.mean(recent_cash) < -small):
            gap = max(0.0, -float(np.mean(recent_cash))) if recent_cash else 0.0
            cash_in = float(np.mean([m["revenue_cash"] for m in fs["monthly"] if not m["partial"]][-3:] or [0.0]))
            overdue = (fs.get("receivables") or {}).get("overdue_total") or 0.0
            recs.append({"priority": "high", "title": "Set a break-even plan",
                         "action": f"Close a monthly cash gap of about {fmt_money(gap, s)}{ctx.incl}"
                                   + (f", which is {fmt_pct(gap / cash_in, 0)} of what customers pay a month" if cash_in else "")
                                   + "." + (f" Measured savings cover {fmt_money(scenario['measured']['monthly_savings'], s)} of it."
                                            if scenario["measured"]["monthly_savings"] else "")
                                   + (f" Overdue invoices ({fmt_money(overdue, s)}) cover {overdue / gap:.1f} months of it once."
                                      if overdue and gap else ""),
                         "rationale": f"Last-3-month average operating cash loss is {fmt_money(gap, s)}/month "
                                      "(cash basis); base forecast "
                                      + (f"reaches break-even in {month_label(be)}." if be else
                                         "does not reach break-even within the horizon."),
                         "impact": f"{fmt_money(gap * 12, s)} a year less cash used",
                         "timeframe": f"By {month_label(be)}" if be else "Start this month",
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
                         "action": "Chase the top overdue customers this week"
                                   + (f" (start with {rc['top_overdue'][0]['party']}, "
                                      f"{fmt_money(rc['top_overdue'][0]['overdue'], s)})" if rc["top_overdue"] else "")
                                   + (", and pause supply to those who have stopped paying: "
                                      + ", ".join(r["party"] for r in rc["stopped_paying"][:4]) if rc["stopped_paying"] else "")
                                   + ".",
                         "rationale": f"{fmt_money(rc['overdue_total'], s)}{ctx.incl} is overdue "
                                      f"({fmt_pct(rc['overdue_share_of_monthly_revenue'])} of {rc['monthly_revenue_label']}); "
                                      f"{len(rc['stopped_paying'])} customer(s) have stopped paying; average "
                                      f"{rc['collection']['average_days_to_collect']} days to collect. Receivables "
                                      f"triggers fired: {', '.join(rc['risk'].get('triggers_fired') or ['share of revenue'])}.",
                         "impact": f"Up to {fmt_money(rc['overdue_total'], s)}{ctx.incl} cash", "timeframe": "30 days",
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
                         "impact": f"~{fmt_money(pb['chronic_cash_tied_up'], s)}{ctx.incl} cash brought forward",
                         "timeframe": "This quarter",
                         "impact_amount": pb["chronic_cash_tied_up"], "impact_kind": "cash brought forward",
                         "evidence": "measured", "confidence_key": "late_payers",
                         "linked_risks": ["Chronic late payers", "Overdue receivables"]})
        recs += self._working_capital(fs, recs, s)
        for x in (fs.get("revenue_drops") or [])[:2]:
            name = f"Revenue drop: {x['name']} {month_label(x['month'])}"
            if name not in risk_names:
                continue
            recs.append({"priority": "medium" if x["recovered"] else "high",
                         "title": f"Find out why {x['name']} fell in {month_label(x['month'])}",
                         "action": _drop_action(x),
                         "rationale": f"{fmt_money(x['shortfall'], s)}{ctx.rep} below its usual level. "
                                      f"{_sentence(x['explanation'])}",
                         "impact": f"{fmt_money(x['shortfall'], s)}{ctx.rep} of sales lost in the month",
                         "timeframe": "This month" if x["recovered"] else "This week", "linked_risks": [name]})
        # what the files show when compared with each other: recover money, then fix the control
        for x in fs.get("cross_checks") or []:
            recoverable = x["impact_kind"] is not None
            recs.append({"priority": {"high": "high", "medium": "medium", "low": "low"}[x["severity"]],
                         "title": CROSS_TITLES.get(x["kind"], x["title"])
                                  + (f" ({x['title'].split(' differs')[0]})" if x["kind"] == "summary_mismatch" else ""), "action": x["action"],
                         "rationale": x["detail"],
                         "impact": x.get("impact") or (f"Up to {fmt_money(x['amount'], s)} back" if recoverable else
                                                        f"{fmt_money(x['amount'], s)} to explain"),
                         "timeframe": "This week" if x["severity"] == "high" else "This month",
                         "impact_amount": x["amount"] if recoverable else None, "impact_kind": x["impact_kind"],
                         "evidence": "measured" if recoverable else "none", "confidence": x["confidence"],
                         "confidence_basis": "difference measured between " + ", ".join(x["files"])
                                             if recoverable else "no measurable impact until checked",
                         "linked_risks": [x["title"]]})
        fund = cf["funding"]
        if fund["credit_limit"] and (fund["peak_utilisation"] or 0) >= LIMIT_WARNING:
            draws = sum(x["monthly"] for x in fc["financing_commitments"]["recurring"])
            others = " and ".join(str(x["category"]) for x in sorted(fc["financing_commitments"]["recurring"],
                                                                     key=lambda x: -x["monthly"]))
            recs.append({"priority": "high", "title": "Protect the overdraft headroom",
                         "action": "Plan payments week by week"
                                   + (f", starting with {others}" if others else "")
                                   + (f", and speak to the bank before {month_label(low['month'])}, the lowest month-end in the "
                                      "forecast." if low else "."),
                         "rationale": f"{fmt_pct(fund['peak_utilisation'], 0)} of the overdraft was used on "
                                      f"{fund['lowest_balance_date']}, leaving {fmt_money(fund['lowest_headroom'], s)}. "
                                      + (f"{first_upper(others)} run at {fmt_money(draws, s)} a month." if draws else ""),
                         "impact": f"Keeps more than {fmt_money(max(fund['lowest_headroom'], 0), s)} in hand at the low point",
                         "timeframe": "Now",
                         "linked_risks": ["Overdraft close to its limit", "Overdraft exceeded"]})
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
        buffer = cf["burn"]["cash_buffer_target"] or 0.0
        if net_burn == 0 and cf["current_cash"] > buffer:
            recs.append({"priority": "medium", "title": "Decide how to use the surplus cash",
                         "action": f"Keep the {fmt_money(buffer, s)} safety buffer and decide what the other "
                                   f"{fmt_money(cf['current_cash'] - buffer, s)} is for.",
                         "rationale": f"No cash was burned in the last 3 months and {fmt_money(cf['current_cash'], s)} is on hand.",
                         "impact": f"{fmt_money(cf['current_cash'] - buffer, s)} free to use", "timeframe": "This quarter"})
        if fs["anomalies"]:
            recs.append({"priority": "low", "title": "Review flagged transactions",
                         "action": f"Check the {len(fs['anomalies'])} flagged items against their invoices, starting with "
                                   + "; ".join(f"{a['description'][:40]} ({a['date']}, {fmt_money(abs(a['amount']), s)})"
                                               for a in fs["anomalies"][:3]) + ".",
                         "rationale": f"{sum(a['severity'] == 'high' for a in fs['anomalies'])} of them show two or more warning "
                                      "signs, an extreme amount or an unrefunded duplicate.",
                         "impact": f"{fmt_money(sum(abs(a['amount']) for a in fs['anomalies'] if a['severity'] == 'high'), s)} in "
                                   "the high-severity items",
                         "timeframe": "2 weeks", "linked_risks": ["Unusual transactions"]})
        ahead, wape = fc["monthly_forecast"][0], fc["methodology"]["revenue_model"]["backtest_wape"]
        recs.append({"priority": "low", "title": f"Compare {month_label(ahead['month'])} with this forecast",
                     "action": f"Add {month_label(ahead['month'])} to the input files and run again. This forecast expects "
                               f"{fmt_money(ahead['revenue']['forecast'], s)}{ctx.incl} from sales and a closing balance of "
                               f"{fmt_money(ahead['cash_balance']['base'], s)}.",
                     "rationale": f"Forecast confidence is {fc['methodology']['confidence']['level']}"
                                  + (f": past forecasts of receipts were wrong by {fmt_pct(wape, 0)} on average."
                                     if wape is not None else "."),
                     "impact": "Shows how far the forecast can be trusted",
                     "timeframe": f"After {month_label(ahead['month'])} closes"})
        self._score(recs, risks, self._materiality(ctx, fs), s)
        # rank: the answer to the most severe risk, then priority, then evidence-based impact x confidence, then measured
        # before benchmark-based
        lead = self._lead(recs, risks, s)
        recs.sort(key=lambda r: (r is not lead, PRIORITY_ORDER[r["priority"]], -r["score"], r["benchmark_based"]))
        for i, r in enumerate(recs, 1):
            r["rank"] = i
        return recs

    @staticmethod
    def _working_capital(fs: dict, recs: list[dict], s: str) -> list[dict]:
        """One recommendation for each working-capital level outside its normal range. Receivables already covered by
        'Collect overdue invoices' are added to it, so the same money is not counted twice."""
        out = []
        for x in fs.get("working_capital") or []:
            if x["state"] == "normal":
                continue
            kind, amt, name = x["metric"], x["amount_outside_usual"], f"{x['metric'].capitalize()} days {x['state']} normal"
            why = (f"{kind.capitalize()} days are {x['days']:.0f}, against {x['usual_days']:.0f} in {x['compared_with']}; "
                   f"the difference is worth {fmt_money(amt, s)}{x['tax']}.")
            base = {"rationale": why, "timeframe": "This quarter", "impact_amount": amt, "evidence": "measured",
                    "confidence_key": f"{kind}_days", "linked_risks": [name], "priority": "medium"}
            if kind == "receivable" and x["state"] == "above":
                collect = next((r for r in recs if r["title"] == "Collect overdue invoices"), None)
                if collect:
                    collect["rationale"] += f" {why}"
                    collect["linked_risks"] = [*collect["linked_risks"], name]
                    continue
                out.append({**base, "title": f"Bring receivable days back to {x['usual_days']:.0f}",
                            "action": "Invoice on the day of delivery and chase each invoice on its due date.",
                            "impact": f"~{fmt_money(amt, s)} cash brought forward", "impact_kind": "cash brought forward"})
            elif kind == "stock" and x["state"] == "above":
                out.append({**base, "title": f"Bring stock days back to {x['usual_days']:.0f}",
                            "action": "Hold new purchases of the slowest items until stock is back to its usual level, and clear "
                                      "what has not moved.",
                            "impact": f"~{fmt_money(amt, s)} cash released from stock", "impact_kind": "one-off cash"})
            elif kind == "stock":
                out.append({**base, "title": "Check that stock covers the orders ahead",
                            "action": "Compare stock with the orders and sales forecast for the next 3 months, and reorder the "
                                      "items that will run out first.",
                            "impact": f"{fmt_money(amt, s)} less stock than usual", "impact_kind": "stock shortfall"})
            elif kind == "payable" and x["state"] == "above":
                pay = fs.get("payables") or {}
                top = ", ".join(f"{r['party']} {fmt_money(r['overdue'], s)}" for r in (pay.get("top_overdue") or [])[:3])
                out.append({**base, "title": f"Bring supplier bills back to {x['usual_days']:.0f} days",
                            "action": "Agree a dated payment plan with the suppliers owed most" + (f" ({top})" if top else "")
                                      + ", so that the overdue amount falls each month.",
                            "impact": f"{fmt_money(amt, s)} of supplier debt above the usual level",
                            "impact_kind": "supplier debt above usual",
                            "linked_risks": [name, "Overdue supplier bills", "Suppliers are being paid later"]})
            elif kind == "payable":
                out.append({**base, "title": f"Use suppliers' full credit again ({x['usual_days']:.0f} days)",
                            "action": "Pay each bill on its due date rather than before it, unless an early-payment discount is "
                                      "worth more.",
                            "impact": f"~{fmt_money(amt, s)} kept for longer", "impact_kind": "cash kept for longer"})
        return out

    @staticmethod
    def _lead(recs: list[dict], risks: list[dict], s: str) -> dict | None:
        """The recommendation that goes first: of those with an impact measured from the data, the one that answers the most
        severe risk (when several do: money the step brings in before revenue merely at risk, then the largest score). Its priority becomes at least that risk's severity."""
        sev = {r["risk"]: r["severity"] for r in risks}
        able = [r for r in recs if r["evidence_impact"] and r["fired_risks"]]
        if not able:
            return None
        lead = min(able, key=lambda r: (min(PRIORITY_ORDER[sev[x]] for x in r["fired_risks"]),
                                          r["impact_kind"] == "annual revenue at risk", -r["score"]))
        worst = min(lead["fired_risks"], key=lambda x: PRIORITY_ORDER[sev[x]])
        top = min([PRIORITY_ORDER[sev[worst]]] + [PRIORITY_ORDER[r["priority"]] for r in recs])
        if PRIORITY_ORDER[lead["priority"]] > top:
            lead.setdefault("priority_before_rule", lead["priority"])
            lead["priority"] = next(k for k, v in PRIORITY_ORDER.items() if v == top)
        lead["lead"] = True
        lead["priority_reason"] = (f"first because it answers the most severe risk that has a measured answer: {worst} "
                                   f"({sev[worst]}), worth {fmt_money(lead['evidence_impact'], s)}")
        return lead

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
        rest = [r for r in d["recommendations"] if not r.get("lead")]
        recomputed = sum(o["monthly_savings"] or 0 for o in d["cost_opportunities"] if o["recurring"])
        return [
            self.check_close("savings scenario sums opportunities", sc["monthly_savings"], recomputed, tol=0.05),
            self.check_true("net burn after savings is not above before",
                            sc["net_burn_after"] <= sc["net_burn_before"] + 0.01),
            self.check_true("every recommendation has a rationale",
                            all(r.get("rationale") for r in d["recommendations"])),
            self.check_true("savings estimates are non-negative",
                            all((o["monthly_savings"] or 0) >= 0 for o in d["cost_opportunities"])),
            self.check_true("the first recommendation answers the most severe risk that has a measured answer",
                            *self._first_ok(d["recommendations"], d["risks"])),
            self.check_true("the others rank by priority, then evidence-based impact x confidence",
                            all((PRIORITY_ORDER[a["priority"]], -a["score"]) <= (PRIORITY_ORDER[b["priority"]], -b["score"])
                                for a, b in zip(rest, rest[1:]))),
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
    def _first_ok(recs: list[dict], risks: list[dict]) -> tuple[bool, str]:
        sev = {r["risk"]: PRIORITY_ORDER[r["severity"]] for r in risks}
        answered = [sev[x] for r in recs if r["evidence_impact"] for x in r["fired_risks"]]
        if not answered:
            return True, "no risk has a recommendation with a measured impact"
        first = recs[0]
        return (bool(first["evidence_impact"]) and min((sev[x] for x in first["fired_risks"]), default=9) == min(answered),
                first["title"])

    @staticmethod
    def render_ranking(recs: list[dict], s: str) -> list[str]:
        """Ranking table: priority, then evidence-based impact x confidence; shared with the CFO report."""
        thr = recs[0]["materiality_threshold"] if recs else 0
        return [("The first one answers the most severe risk with an impact measured from the data. " if recs and recs[0].get("lead")
                 else "") + f"Ranked by priority, then score = evidence-based impact x confidence. Assumption-based impacts score "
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

    @staticmethod
    def _assumptions(d: dict, ctx: PipelineContext) -> list[str]:
        """Only the assumptions this run used."""
        present = {c["std_category"] for c in ctx.results["financial_summary"]["expense_categories"]}
        bench = {k: v for k, v in ctx.config.benchmarks.items() if k in present}
        out = []
        if bench:
            out.append("- Reference spend ceilings (share of revenue) for the cost types this company has: "
                       + ", ".join(f"{k} {v:.0%}" for k, v in bench.items())
                       + ". They are rough, general figures; set your own in company_profile.json (benchmarks).")
        out += [f"- {o['title']}: {o['basis']}" for o in d["cost_opportunities"] if o.get("estimate_basis") in BENCHMARK_BASES]
        return out or ["- None: no figure in this section rests on an assumption."]

    def render(self, d: dict, ctx: PipelineContext) -> str:
        s = ctx.sym
        sc = d["savings_scenario"]
        L = [f"# Financial Strategy - {ctx.config.company_name}", "",
             f"*Agent 4: {self.name} | Built from the outputs of Agents 1-3.*", "",
             f"## Financial health: **{d['health']['status']}**", "",
             _sentence("; ".join(d["health"]["reasons"])), "", f"*Rule:* {d['health']['rule']}", "",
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
              *self._assumptions(d, ctx), ""]
        return "\n".join(L)
