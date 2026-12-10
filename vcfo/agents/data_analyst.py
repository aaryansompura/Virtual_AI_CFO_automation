"""Agent 1 - Financial Data Analyst: revenue, expenses, P&L, categories, monthly trends, unusual transactions."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ..analytics import herfindahl, last_vs_prior, robust_z, trend_stats
from ..classification import FIN_IN, FIN_OUT, INVESTING, OPEX, REVENUE, TRANSFER
from ..utils import fmt_money, fmt_pct, md_table, month_label, r2, safe_div
from .base import Agent, Check, PipelineContext


_POOLED = re.compile(r"\b(stripe|paypal|shopify|square|payout|settlement|app store|google play|amazon payments)\b",
                     re.I)


def _payer_name(desc: str, counterparty: str) -> str:
    name = counterparty or desc or "Unknown"
    name = re.sub(r"(inv(oice)?|ref|#|no\.?)\s*[\w-]*\d[\w-]*", " ", name, flags=re.I)
    name = re.sub(r"\b[\w-]*\d[\w-]*\b", " ", name)
    name = re.sub(r"[-_:|/]+", " ", name)
    name = " ".join(name.split()).strip(" .,")
    return name[:60] or "Unknown"


class FinancialDataAnalystAgent(Agent):
    key = "financial_summary"
    name = "Financial Data Analyst"
    output_file = "insights/financial_summary.md"

    # ------------------------------------------------------------------ analysis
    def analyze(self, ctx: PipelineContext) -> dict[str, Any]:
        cfg = ctx.config
        tx = ctx.transactions
        months, full = ctx.months, ctx.full_months
        rev = tx[tx["flow"] == REVENUE]
        exp = tx[tx["flow"] == OPEX]

        total_rev = float(rev["amount"].sum())
        total_exp = float(-exp["amount"].sum())
        net = total_rev - total_exp

        m_rev = rev.groupby("month")["amount"].sum().reindex(months, fill_value=0.0)
        m_exp = (-exp.groupby("month")["amount"].sum()).reindex(months, fill_value=0.0)
        m_net = m_rev - m_exp
        monthly = []
        prev = None
        for m in months:
            r, e = float(m_rev[m]), float(m_exp[m])
            monthly.append({"month": str(m), "revenue": r2(r), "expenses": r2(e), "net_profit": r2(r - e),
                            "net_margin": r2(safe_div(r - e, r), 4),
                            "revenue_growth": r2(safe_div(r - prev, abs(prev)) if prev else None, 4),
                            "partial": str(m) in ctx.validation.partial_months})
            prev = r

        n_full = max(len(full), 1)
        trends = {"revenue": trend_stats(m_rev.reindex(full)),
                  "expenses": trend_stats(m_exp.reindex(full)),
                  "net_profit": trend_stats(m_net.reindex(full))}

        # -- expense categories
        cats = []
        for cat, g in exp.groupby("category"):
            total = float(-g["amount"].sum())
            series = (-g.groupby("month")["amount"].sum()).reindex(full, fill_value=0.0)
            recent, prior, change = last_vs_prior(series)
            cats.append({"category": cat, "std_category": g["std_category"].mode().iat[0],
                         "total": r2(total), "share_of_expenses": r2(safe_div(total, total_exp), 4),
                         "share_of_revenue": r2(safe_div(total, total_rev), 4),
                         "transactions": int(len(g)), "months_active": int(g["month"].nunique()),
                         "avg_monthly": r2(float(series.sum()) / n_full), "recent_3m_avg": r2(recent),
                         "prior_3m_avg": r2(prior), "recent_change": r2(change, 4),
                         "monthly": {str(k): r2(v) for k, v in series.items()}})
        cats.sort(key=lambda c: -c["total"])

        # -- revenue streams & customer concentration
        streams = [{"category": c, "total": r2(float(g["amount"].sum())),
                    "share": r2(safe_div(float(g["amount"].sum()), total_rev), 4)}
                   for c, g in rev.groupby("category")]
        streams.sort(key=lambda s: -(s["total"] or 0))
        payer = [_payer_name(d, c) for d, c in zip(rev["description"], rev["counterparty"])]
        by_payer = rev.assign(payer=payer).groupby("payer")["amount"].sum().sort_values(ascending=False)
        by_payer = by_payer[by_payer > 0]
        shares = by_payer / by_payer.sum() if by_payer.sum() > 0 else by_payer * 0
        # Payouts from Stripe/PayPal/etc. bundle many customers, so they are not a single-customer risk.
        pooled = [k for k in by_payer.index if _POOLED.search(k)]
        named = shares.drop(pooled)
        customers = {
            "basis": "counterparty column" if (rev["counterparty"] != "").any() else "transaction description",
            "distinct_sources": int(len(by_payer)),
            "pooled_sources": pooled,
            "pooled_share": r2(float(shares[pooled].sum()), 4) if pooled else 0.0,
            "top": [{"name": k, "total": r2(v), "share": r2(shares[k], 4), "pooled": k in pooled}
                    for k, v in by_payer.head(6).items()],
            "top_customer": ({"name": named.index[0], "total": r2(float(by_payer[named.index[0]])),
                              "share": r2(float(named.iloc[0]), 4)} if len(named) else None),
            "top_share": r2(float(named.iloc[0]), 4) if len(named) else None,
            "hhi": r2(herfindahl(named), 4) if len(named) else None,
        }

        non_op = {
            "financing_inflows": r2(float(tx.loc[tx["flow"] == FIN_IN, "amount"].sum())),
            "financing_outflows": r2(float(-tx.loc[tx["flow"] == FIN_OUT, "amount"].sum())),
            "investing_outflows": r2(float(-tx.loc[tx["flow"] == INVESTING, "amount"].sum())),
            "transfers_excluded": int((tx["flow"] == TRANSFER).sum()),
        }

        anomalies = self._anomalies(tx, m_exp, months, cfg.anomaly_z_threshold, cfg.large_txn_share)

        data = {
            "period": {"start": ctx.validation.date_start, "end": ctx.validation.date_end,
                       "months": len(months), "full_months": len(full),
                       "partial_months": ctx.validation.partial_months},
            "totals": {"revenue": r2(total_rev), "expenses": r2(total_exp), "net_profit": r2(net),
                       "net_margin": r2(safe_div(net, total_rev), 4),
                       "avg_monthly_revenue": r2(float(m_rev.reindex(full).mean())),
                       "avg_monthly_expenses": r2(float(m_exp.reindex(full).mean())),
                       "operating_transactions": int(len(rev) + len(exp))},
            "monthly": monthly,
            "trends": trends,
            "expense_categories": cats,
            "revenue_streams": streams,
            "customers": customers,
            "non_operating": non_op,
            "anomalies": anomalies,
        }
        data["insights"] = self._insights(data, ctx)
        return data

    def _anomalies(self, tx: pd.DataFrame, m_exp: pd.Series, months, z_thr: float, big_share: float) -> list:
        found: dict[int, dict] = {}

        def flag(idx: int, reason: str, score: float):
            r = tx.loc[idx]
            entry = found.setdefault(idx, {"date": str(r["date"].date()), "description": r["description"],
                                           "category": r["category"], "amount": r2(float(r["amount"])),
                                           "source": f"{r['source']} row {r['source_row']}", "reasons": [],
                                           "score": 0.0})
            entry["reasons"].append(reason)
            entry["score"] = max(entry["score"], score)

        op = tx[tx["flow"].isin([REVENUE, OPEX])]
        op = op.assign(payee=[_payer_name(d, c) for d, c in zip(op["description"], op["counterparty"])])
        # 1a. recurring payees (4+ charges) are compared with their own history, so a normally large
        #     subscription is not flagged just for being bigger than the category's typical item
        payee_size = op.groupby(["category", "payee"])["amount"].transform("size")
        for (cat, payee), g in op[payee_size >= 4].groupby(["category", "payee"]):
            z = robust_z(g["amount"].abs().to_numpy())
            med = float(g["amount"].abs().median())
            for idx, zi, amt in zip(g.index, z, g["amount"].abs()):
                # also require a material deviation (25%+), so tiny wobbles in very regular bills are ignored
                if zi > z_thr and med > 0 and (amt - med) / med >= 0.25:
                    flag(idx, f"{zi:.1f} robust std-devs above this payee's usual amount (median {fmt_money(med)})",
                         float(zi))
        # 1b. rare payees are compared with every transaction in their category
        for cat, g in op.groupby("category"):
            if len(g) < 5:
                continue
            z = robust_z(g["amount"].abs().to_numpy())
            med = float(g["amount"].abs().median())
            for idx, zi in zip(g.index, z):
                if zi > z_thr and payee_size[idx] < 4:
                    flag(idx, f"{zi:.1f} robust std-devs above the typical '{cat}' amount "
                              f"(median {fmt_money(med)})", float(zi))
        # 2. large one-off payment: big share of its month's expenses in a non-recurring category
        exp = tx[tx["flow"] == OPEX]
        active = exp.groupby("category")["month"].nunique()
        for idx, r in exp.iterrows():
            month_total = float(m_exp.get(r["month"], 0.0))
            if month_total <= 0:
                continue
            share = -r["amount"] / month_total
            if share > big_share and active.get(r["category"], 0) < max(2, 0.5 * len(months)):
                flag(idx, f"one-off payment = {share:.0%} of {month_label(r['month'])} "
                          f"expenses in a non-recurring category", 3.0 + share * 5)
        # 3. exact duplicates within a file
        for idx in tx.index[tx["duplicate_flag"]]:
            flag(idx, "possible duplicate: same date, amount, description and category as another row", 3.0)
        # 4. large rows that matched no category rule
        if len(op) >= 10:
            p95 = float(op["amount"].abs().quantile(0.95))
            for idx in op.index[(op["classified_by"] == "sign-fallback") & (op["amount"].abs() >= p95)]:
                flag(idx, "large transaction that matched no category rule - verify what it is", 2.0)
        out = sorted(found.values(), key=lambda a: (-a["score"], -abs(a["amount"])))
        for a in out:
            a["score"] = r2(a["score"])
            a["reason"] = "; ".join(a.pop("reasons"))
        return out[:100]

    def _insights(self, d: dict, ctx: PipelineContext) -> list[dict]:
        s = ctx.sym
        t, tr = d["totals"], d["trends"]
        ins = []
        profit_word = "profit" if t["net_profit"] >= 0 else "loss"
        ins.append({"finding": f"Operating {profit_word} of {fmt_money(abs(t['net_profit']), s)} on revenue of "
                               f"{fmt_money(t['revenue'], s)} (net margin {fmt_pct(t['net_margin'])}).",
                    "how": "Revenue = sum of transactions classified as revenue; expenses = sum of operating "
                           "expense transactions (refunds net off); margin = net / revenue. Financing, investing "
                           "and transfers are excluded."})
        rv = tr["revenue"]
        if rv["cmgr"] is not None:
            ins.append({"finding": f"Revenue is {rv['direction']}: compound monthly growth {fmt_pct(rv['cmgr'], 1, True)}"
                                   f", trend slope {fmt_money(rv['slope_per_month'], s)}/month "
                                   f"(R² {rv['r_squared']}).",
                        "how": "CMGR compares the average of the first 3 and last 3 full months; slope is an OLS "
                               "line fitted to monthly revenue."})
        ex = tr["expenses"]
        if ex["cmgr"] is not None and rv["cmgr"] is not None:
            gap = ex["cmgr"] - rv["cmgr"]
            verdict = "faster than" if gap > 0.005 else "slower than" if gap < -0.005 else "in line with"
            ins.append({"finding": f"Expenses are growing {verdict} revenue "
                                   f"({fmt_pct(ex['cmgr'], 1, True)} vs {fmt_pct(rv['cmgr'], 1, True)} per month).",
                        "how": "Same CMGR method applied to monthly operating expenses."})
        if d["expense_categories"]:
            top = d["expense_categories"][0]
            ins.append({"finding": f"Largest cost: {top['category']} at {fmt_money(top['total'], s)} "
                                   f"({fmt_pct(top['share_of_expenses'])} of expenses).",
                        "how": "Expense transactions grouped by category."})
            movers = [c for c in d["expense_categories"] if c["recent_change"] is not None
                      and c["recent_change"] > 0.25 and (c["recent_3m_avg"] or 0) > 0.02 * (t["avg_monthly_expenses"] or 0)]
            for c in movers[:3]:
                ins.append({"finding": f"{c['category']} spend rose {fmt_pct(c['recent_change'], 0, True)}: "
                                       f"{fmt_money(c['recent_3m_avg'], s)}/month in the last 3 months vs "
                                       f"{fmt_money(c['prior_3m_avg'], s)} before.",
                            "how": "Average of the last 3 full months vs the 3 months before them."})
        cu = d["customers"]
        if cu["top_customer"] is not None and cu["distinct_sources"] > 1:
            pooled = (f" Payment-processor payouts ({fmt_pct(cu['pooled_share'])} of revenue) pool many customers "
                      "and are excluded from this test." if cu["pooled_sources"] else "")
            ins.append({"finding": f"Largest single customer '{cu['top_customer']['name']}' contributed "
                                   f"{fmt_pct(cu['top_share'])} of revenue.{pooled}",
                        "how": f"Revenue grouped by payer name taken from the {cu['basis']}; share = payer revenue / "
                               "total revenue."})
        if d["anomalies"]:
            ins.append({"finding": f"{len(d['anomalies'])} unusual transaction(s) flagged for review.",
                        "how": "Robust z-score within each category, one-off large payments, duplicates and "
                               "large unclassified items (see table)."})
        return ins

    # ------------------------------------------------------------------ verification
    def verify(self, d: dict, ctx: PipelineContext) -> list[Check]:
        t = d["totals"]
        return [
            self.check_finite("totals are numeric", t),
            self.check_close("monthly revenue reconciles to total", sum(m["revenue"] for m in d["monthly"]),
                             t["revenue"], tol=1.0),
            self.check_close("monthly expenses reconcile to total", sum(m["expenses"] for m in d["monthly"]),
                             t["expenses"], tol=1.0),
            self.check_close("expense categories reconcile to total",
                             sum(c["total"] for c in d["expense_categories"]), t["expenses"], tol=1.0),
            self.check_close("net profit = revenue - expenses", t["revenue"] - t["expenses"], t["net_profit"],
                             tol=0.05),
            self.check_true("monthly table covers every month", len(d["monthly"]) == len(ctx.months),
                            f"{len(d['monthly'])} rows for {len(ctx.months)} months"),
        ]

    # ------------------------------------------------------------------ rendering
    def render(self, d: dict, ctx: PipelineContext) -> str:
        s = ctx.sym
        t, p = d["totals"], d["period"]
        L = [f"# Financial Summary - {ctx.config.company_name}", "",
             f"*Agent 1: {self.name} | Period {p['start']} to {p['end']} ({p['months']} months, "
             f"{p['full_months']} full) | All figures computed in Python from validated transactions.*", "",
             "## Headline figures", "",
             md_table(["Metric", "Value", "How it is calculated"], [
                 ("Total revenue", fmt_money(t["revenue"], s), "Sum of revenue-class transactions"),
                 ("Total operating expenses", fmt_money(t["expenses"], s), "Sum of operating-expense transactions"),
                 ("Net profit / (loss)", fmt_money(t["net_profit"], s), "Revenue - expenses"),
                 ("Net margin", fmt_pct(t["net_margin"]), "Net profit / revenue"),
                 ("Avg monthly revenue", fmt_money(t["avg_monthly_revenue"], s), "Mean over full months"),
                 ("Avg monthly expenses", fmt_money(t["avg_monthly_expenses"], s), "Mean over full months"),
             ], "lrl"), "",
             "## Key insights", ""]
        for i in d["insights"]:
            L.append(f"- **{i['finding']}**  \n  *How:* {i['how']}")
        L += ["", "## Monthly trend", "",
              md_table(["Month", "Revenue", "Expenses", "Net profit", "Margin", "Rev. growth"],
                       [(month_label(m["month"]) + (" (partial)" if m["partial"] else ""),
                         fmt_money(m["revenue"], s), fmt_money(m["expenses"], s), fmt_money(m["net_profit"], s),
                         fmt_pct(m["net_margin"]), fmt_pct(m["revenue_growth"], 1, True)) for m in d["monthly"]]),
              "", "### Trend statistics (full months only)", "",
              md_table(["Series", "Direction", "Slope / month", "CMGR", "R²", "Last 3m vs prior 3m"],
                       [(k.replace("_", " ").title(), v["direction"], fmt_money(v["slope_per_month"], s),
                         fmt_pct(v["cmgr"], 1, True), v["r_squared"] if v["r_squared"] is not None else "n/a",
                         fmt_pct(v["recent_change"], 1, True)) for k, v in d["trends"].items()]), "",
              "## Expense categories", "",
              md_table(["Category", "Total", "% of expenses", "% of revenue", "Avg / month", "Last 3m vs prior",
                        "Txns"],
                       [(c["category"], fmt_money(c["total"], s), fmt_pct(c["share_of_expenses"]),
                         fmt_pct(c["share_of_revenue"]), fmt_money(c["avg_monthly"], s),
                         fmt_pct(c["recent_change"], 0, True), c["transactions"]) for c in d["expense_categories"]]),
              "", "## Revenue", "",
              md_table(["Stream", "Total", "Share"], [(r["category"], fmt_money(r["total"], s), fmt_pct(r["share"]))
                                                      for r in d["revenue_streams"]]), "",
              f"Top revenue sources (grouped by {d['customers']['basis']}, "
              f"{d['customers']['distinct_sources']} distinct):", "",
              md_table(["Source", "Revenue", "Share"],
                       [(c["name"] + (" (pooled payouts)" if c["pooled"] else ""), fmt_money(c["total"], s),
                         fmt_pct(c["share"])) for c in d["customers"]["top"]]), "",
              "## Non-operating items (excluded from P&L)", "",
              md_table(["Item", "Amount"], [
                  ("Financing inflows (equity / loans)", fmt_money(d["non_operating"]["financing_inflows"], s)),
                  ("Financing outflows (repayments / distributions)",
                   fmt_money(d["non_operating"]["financing_outflows"], s)),
                  ("Investing outflows (capex)", fmt_money(d["non_operating"]["investing_outflows"], s)),
                  ("Internal transfers ignored (rows)", d["non_operating"]["transfers_excluded"]),
              ]), "", "## Unusual transactions", ""]
        if d["anomalies"]:
            L.append(md_table(["Date", "Description", "Category", "Amount", "Why flagged", "Source"],
                              [(a["date"], a["description"][:50], a["category"], fmt_money(a["amount"], s, 2),
                                a["reason"], a["source"]) for a in d["anomalies"][:25]], "llllll"))
            if len(d["anomalies"]) > 25:
                L.append(f"\n*{len(d['anomalies']) - 25} more in output/data/financial_summary.json.*")
        else:
            L.append("No unusual transactions detected.")
        L += ["", "## Method notes", "",
              "- Figures are **cash-basis**: transactions are recognised on the date money moved. Accruals, "
              "deferred revenue and depreciation are not modelled.",
              f"- Unusual-size test: modified z-score `0.6745 x (x - median) / MAD` within each category; "
              f"flagged above {ctx.config.anomaly_z_threshold}.",
              f"- One-off test: a single payment above {ctx.config.large_txn_share:.0%} of its month's expenses in "
              "a category active in fewer than half the months.",
              "- Partial months are included in totals but excluded from trend statistics and averages.", ""]
        return "\n".join(L)
