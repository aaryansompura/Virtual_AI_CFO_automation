"""Agent 1 - Financial Data Analyst: revenue, expenses, P&L, categories, monthly trends, unusual transactions."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ..analytics import herfindahl, last_vs_prior, robust_z, trend_stats
from ..classification import FINANCING, INVESTING, OPERATING_REVENUE, OPEX, OTHER_INCOME, TRANSFER
from ..utils import fmt_money, fmt_pct, md_table, month_label, r2, safe_div
from .base import Agent, Check, PipelineContext


CHANNEL_MIN_REFS = 5        # distinct order / invoice references per active month that mark a sales channel
CHANNEL_MIN_RECEIPTS = 10   # receipts per active month that mark a channel when there are no references
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
REFUND_WINDOW_DAYS = 180    # a later receipt of the same amount from the same payee within this many days
                            # is treated as the refund of a duplicate payment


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
        # profit, margin and growth use operating revenue and operating expense only
        rev = tx[tx["flow"] == OPERATING_REVENUE]
        exp = tx[tx["flow"] == OPEX]
        oth = tx[tx["flow"] == OTHER_INCOME]
        total_other = float(oth["amount"].sum())
        m_oth = oth.groupby("month")["amount"].sum().reindex(months, fill_value=0.0)

        # cash view: when the cash moved (always computed; cash flow, burn, runway, health use it)
        m_rev_cash = rev.groupby("month")["amount"].sum().reindex(months, fill_value=0.0)
        m_exp_cash = (-exp.groupby("month")["amount"].sum()).reindex(months, fill_value=0.0)
        # reporting basis (profit, margin, growth): accrual uses invoice / bill documents where they exist
        docs = ctx.documents or {}
        basis = docs.get("reporting_basis", "cash")
        recv, payb = docs.get("receivables"), docs.get("payables")

        def doc_series(a: dict | None, fallback: pd.Series) -> pd.Series:
            if basis != "accrual" or not a:
                return fallback
            s_ = pd.Series({pd.Period(m["month"], freq="M"): m["accrual"] for m in a["monthly"]})
            return s_.reindex(months, fill_value=0.0)

        m_rev = doc_series(recv, m_rev_cash)
        m_exp = doc_series(payb, m_exp_cash)
        if basis != "accrual":
            basis_label = "cash basis (revenue and expenses when the cash moves)"
        elif recv and payb:
            basis_label = "accrual basis (revenue and expenses on invoice / bill dates)"
        elif recv:
            basis_label = "accrual revenue, cash-basis expenses (no payables data)"
        else:
            basis_label = "cash-basis revenue (no receivables data), accrual expenses"
        total_rev, total_exp = float(m_rev.sum()), float(m_exp.sum())
        net = total_rev - total_exp
        cash_rev, cash_exp = float(m_rev_cash.sum()), float(m_exp_cash.sum())
        recv_change = ({pd.Period(m["month"], freq="M"): m["change_in_outstanding"] for m in recv["monthly"]}
                       if recv else {})

        m_net = m_rev - m_exp
        monthly = []
        prev = None
        for m in months:
            r, e = float(m_rev[m]), float(m_exp[m])
            rc, ec = float(m_rev_cash[m]), float(m_exp_cash[m])
            monthly.append({"month": str(m), "revenue": r2(r), "expenses": r2(e), "operating_profit": r2(r - e),
                            "operating_margin": r2(safe_div(r - e, r), 4),
                            "other_income": r2(float(m_oth[m])),
                            "revenue_growth": r2(safe_div(r - prev, abs(prev)) if prev else None, 4),
                            "revenue_cash": r2(rc), "expenses_cash": r2(ec), "operating_profit_cash": r2(rc - ec),
                            "operating_margin_cash": r2(safe_div(rc - ec, rc), 4),
                            "change_in_receivables": r2(recv_change.get(m)) if recv else None,
                            "partial": str(m) in ctx.validation.partial_months})
            prev = r

        n_full = max(len(full), 1)
        trends = {"revenue": trend_stats(m_rev.reindex(full)),
                  "expenses": trend_stats(m_exp.reindex(full)),
                  "operating_profit": trend_stats(m_net.reindex(full))}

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
        if basis == "accrual" and recv:
            streams = [{"category": x["stream"], "total": r2(x["total"]), "share": r2(safe_div(x["total"], total_rev), 4)}
                       for x in recv["streams"]]
        else:
            streams = [{"category": c, "total": r2(float(g["amount"].sum())),
                        "share": r2(safe_div(float(g["amount"].sum()), total_rev), 4)}
                       for c, g in rev.groupby("category")]
        streams.sort(key=lambda s: -(s["total"] or 0))
        customers = self._customers(rev, cfg)

        def amt(cls: str, sign: int) -> float:
            a = tx.loc[tx["flow"] == cls, "amount"]
            return float(a[a > 0].sum()) if sign > 0 else float(-a[a < 0].sum())

        non_op = {
            "other_income": r2(total_other),
            "other_income_lines": [{"category": c, "total": r2(float(g["amount"].sum()))}
                                   for c, g in oth.groupby("std_category")],
            "financing_inflows": r2(amt(FINANCING, 1)),
            "financing_outflows": r2(amt(FINANCING, -1)),
            "investing_outflows": r2(amt(INVESTING, -1)),
            "investing_inflows": r2(amt(INVESTING, 1)),
            "transfers_excluded": int((tx["flow"] == TRANSFER).sum()),
        }

        anomalies = self._anomalies(tx, m_exp_cash, months, cfg.anomaly_z_threshold, cfg.large_txn_share, ctx.sym)

        data = {
            "period": {"start": ctx.validation.date_start, "end": ctx.validation.date_end,
                       "months": len(months), "full_months": len(full),
                       "partial_months": ctx.validation.partial_months},
            "totals": {"basis": basis, "basis_label": basis_label,
                       "revenue": r2(total_rev), "expenses": r2(total_exp), "operating_profit": r2(net),
                       "operating_margin": r2(safe_div(net, total_rev), 4),
                       "cash": {"revenue": r2(cash_rev), "expenses": r2(cash_exp),
                                "operating_profit": r2(cash_rev - cash_exp),
                                "operating_margin": r2(safe_div(cash_rev - cash_exp, cash_rev), 4)},
                       "accrual": ({"revenue": r2(total_rev), "expenses": r2(total_exp), "operating_profit": r2(net),
                                    "operating_margin": r2(safe_div(net, total_rev), 4)}
                                   if basis == "accrual" else None),
                       "other_income": r2(total_other),
                       "profit_after_other_income": r2(net + total_other),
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
            "receivables": self._receivables(recv, m_rev, full, cfg),
        }
        data["insights"] = self._insights(data, ctx)
        return data

    @staticmethod
    def _customers(rev: pd.DataFrame, cfg) -> dict[str, Any]:
        """Revenue concentration across customers. Sales channels (payment processors, online stores,
        marketplaces) collect from many customers, so they are reported separately and left out of the test.

        A payer is a channel when (a) its name or payment method is listed in revenue_channels in the profile,
        or (b) the ledger shows it pooling many separate orders: on average CHANNEL_MIN_REFS or more distinct
        reference IDs per active month (a customer pays about one invoice a month), or, without references,
        CHANNEL_MIN_RECEIPTS or more receipts per active month. Payer names are never matched against a list
        of brands."""
        payer = pd.Series([_payer_name(d, c) for d, c in zip(rev["description"], rev["counterparty"])],
                          index=rev.index)
        r = rev.assign(payer=payer)
        by_payer = r.groupby("payer")["amount"].sum().sort_values(ascending=False)
        by_payer = by_payer[by_payer > 0]
        total = float(by_payer.sum())
        listed = {str(x).strip().lower() for x in (cfg.revenue_channels or [])}
        channels: dict[str, str] = {}
        for name, g in r[r["payer"].isin(by_payer.index)].groupby("payer"):
            methods = {str(m).strip().lower() for m in g["payment_method"] if str(m).strip()} \
                if "payment_method" in g else set()
            active = max(g["month"].nunique(), 1)
            refs = g["reference_id"].replace("", np.nan).dropna() if "reference_id" in g else pd.Series(dtype=str)
            if name.lower() in listed or methods & listed:
                channels[name] = "listed in revenue_channels (company_profile.json)"
            elif len(refs) and refs.nunique() / active >= CHANNEL_MIN_REFS:
                channels[name] = (f"pools many orders: {refs.nunique() / active:.0f} distinct references per "
                                  "month (a single customer pays about one invoice a month)")
            elif not len(refs) and len(g) / active >= CHANNEL_MIN_RECEIPTS:
                channels[name] = f"pools many orders: {len(g) / active:.0f} receipts per month"
        named = by_payer.drop(list(channels))
        shares = named / total if total > 0 else named * 0
        return {
            "basis": "counterparty column" if (rev["counterparty"] != "").any() else "transaction description",
            "distinct_sources": int(len(by_payer)),
            "distinct_customers": int(len(named)),
            "channels": [{"name": k, "total": r2(float(by_payer[k])), "share": r2(float(by_payer[k]) / total, 4),
                          "why": why} for k, why in channels.items()],
            "channel_share": r2(float(by_payer[list(channels)].sum()) / total, 4) if channels and total else 0.0,
            "top": [{"name": k, "total": r2(float(v)), "share": r2(float(shares[k]), 4)}
                    for k, v in named.head(10).items()],
            "top_customer": ({"name": named.index[0], "total": r2(float(named.iloc[0])),
                              "share": r2(float(shares.iloc[0]), 4)} if len(named) else None),
            "top_share": r2(float(shares.iloc[0]), 4) if len(named) else None,
            "top5_share": r2(float(shares.head(5).sum()), 4) if len(named) else None,
            "hhi": r2(herfindahl(named / named.sum()), 4) if len(named) and named.sum() > 0 else None,
            "share_denominator": "all operating revenue receipts (cash), channels included",
        }

    @staticmethod
    def _receivables(recv: dict | None, m_rev: pd.Series, full, cfg) -> dict | None:
        """Receivables analysis from the invoice documents plus the overdue-vs-revenue risk test."""
        if not recv:
            return None
        recent = full[-3:]
        monthly_rev = float(m_rev.reindex(recent).mean()) if len(recent) else float(m_rev.mean())
        share = safe_div(recv["overdue_total"], monthly_rev)
        limit = cfg.receivables_overdue_risk_share
        risk = None
        if share is not None and share > limit:
            risk = {"severity": "high" if share > 2 * limit else "medium",
                    "overdue": recv["overdue_total"], "share_of_monthly_revenue": r2(share, 4),
                    "threshold": limit}
        return {**recv, "monthly_revenue_reference": r2(monthly_rev),
                "monthly_revenue_reference_basis": "average operating revenue of the last 3 full months "
                                                   "(reporting basis)",
                "overdue_share_of_monthly_revenue": r2(share, 4), "overdue_risk_threshold": limit,
                "risk": risk}

    def _anomalies(self, tx: pd.DataFrame, m_exp: pd.Series, months, z_thr: float, big_share: float,
                   sym: str = "") -> list:
        found: dict[int, dict] = {}
        kinds: dict[int, set] = {}

        def flag(idx: int, reason: str, score: float, kind: str = "size"):
            r = tx.loc[idx]
            entry = found.setdefault(idx, {"date": str(r["date"].date()), "description": r["description"],
                                           "category": r["category"], "amount": r2(float(r["amount"])),
                                           "source": f"{r['source']} row {r['source_row']}", "reasons": [],
                                           "score": 0.0})
            entry["reasons"].append(reason)
            entry["score"] = max(entry["score"], score)
            kinds.setdefault(idx, set()).add(kind)

        op = tx[tx["flow"].isin([OPERATING_REVENUE, OPEX])]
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
                    flag(idx, f"{zi:.1f} robust std-devs above this payee's usual amount "
                              f"(median {fmt_money(med, sym)})", float(zi))
        # 1b. rare payees are compared with every transaction in their category
        for cat, g in op.groupby("category"):
            if len(g) < 5:
                continue
            z = robust_z(g["amount"].abs().to_numpy())
            med = float(g["amount"].abs().median())
            for idx, zi in zip(g.index, z):
                if zi > z_thr and payee_size[idx] < 4:
                    flag(idx, f"{zi:.1f} robust std-devs above the typical '{cat}' amount "
                              f"(median {fmt_money(med, sym)})", float(zi))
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
                          f"expenses in a non-recurring category", 3.0 + share * 5, "one-off")
        # 3. exact duplicates within a file, checked against later refunds from the same payee
        dup_info: dict[int, dict] = {}
        receipts = tx[tx["amount"] > 0]
        used_refunds: set = set()
        for idx in tx.index[tx["duplicate_flag"]]:
            r = tx.loc[idx]
            info: dict[str, Any] = {"refunded": None}
            if r["amount"] < 0:
                cand = receipts[(receipts["counterparty"] == r["counterparty"]) & (r["counterparty"] != "")
                                & ((receipts["amount"] - (-r["amount"])).abs() <= 1.0)
                                & (receipts["date"] > r["date"])
                                & (receipts["date"] <= r["date"] + pd.Timedelta(days=REFUND_WINDOW_DAYS))
                                & ~receipts.index.isin(list(used_refunds))]
                if len(cand):
                    ref = cand.sort_values("date").iloc[0]
                    used_refunds.add(cand.sort_values("date").index[0])
                    info["refunded"] = {"date": str(ref["date"].date()), "amount": r2(float(ref["amount"])),
                                        "description": ref["description"],
                                        "source": f"{ref['source']} row {ref['source_row']}"}
            dup_info[idx] = info
            flag(idx, "possible duplicate: same date, amount, description and category as another row"
                 + (f"; refunded on {info['refunded']['date']} ({info['refunded']['source']})"
                    if info["refunded"] else "; no refund found in the ledger"), 3.0, "duplicate")
        # 4. large rows that matched no category rule
        if len(op) >= 10:
            p95 = float(op["amount"].abs().quantile(0.95))
            for idx in op.index[(op["classified_by"] == "direction-fallback") & (op["amount"].abs() >= p95)]:
                flag(idx, "large transaction that matched no category rule - verify what it is", 2.0, "unclassified")

        # ---- severity: how much it matters and how likely it is a real problem
        full_opex = m_exp[m_exp > 0]
        avg_opex = float(full_opex.mean()) if len(full_opex) else 0.0
        payee_all = pd.Series([_payer_name(d, c) for d, c in zip(tx["description"], tx["counterparty"])],
                              index=tx.index)
        for idx, a in found.items():
            k = kinds[idx]
            materiality = abs(a["amount"]) / avg_opex if avg_opex else 0.0
            r = tx.loc[idx]
            # a similar amount to the same payee 10-14 months earlier or later = a yearly charge, not an error
            same = tx[(payee_all == payee_all[idx]) & (tx.index != idx)]
            gap = (same["date"] - r["date"]).dt.days.abs()
            yearly = bool(((gap >= 300) & (gap <= 430)
                           & ((same["amount"].abs() - abs(r["amount"])).abs() <= 0.25 * abs(r["amount"]))).any())
            if "duplicate" in k:
                sev = "low" if dup_info[idx]["refunded"] else "high"
            elif "one-off" in k:
                sev = "high"
            elif "unclassified" in k:
                sev = "medium"
            elif yearly:
                sev = "low"
                a["reasons"].append("a similar amount was paid to the same payee about a year apart (yearly charge)")
            elif a["score"] >= 2 * z_thr and materiality >= 0.05:
                sev = "high"
            elif materiality >= 0.02:
                sev = "medium"
            else:
                sev = "low"
            a["severity"] = sev
            a["materiality"] = r2(materiality, 4)
            if idx in dup_info:
                a["duplicate"] = dup_info[idx]
        out = sorted(found.values(),
                     key=lambda a: (SEVERITY_ORDER[a["severity"]], -abs(a["amount"]), -a["score"]))
        for a in out:
            a["score"] = r2(a["score"])
            a["reason"] = "; ".join(a.pop("reasons"))
        return out[:100]

    def _insights(self, d: dict, ctx: PipelineContext) -> list[dict]:
        s = ctx.sym
        t, tr = d["totals"], d["trends"]
        ins = []
        profit_word = "profit" if t["operating_profit"] >= 0 else "loss"
        cash_view = (f" On a cash basis: operating {'profit' if t['cash']['operating_profit'] >= 0 else 'loss'} of "
                     f"{fmt_money(abs(t['cash']['operating_profit']), s)} "
                     f"({fmt_pct(t['cash']['operating_margin'])})." if t["basis"] == "accrual" else "")
        ins.append({"finding": f"Operating {profit_word} of {fmt_money(abs(t['operating_profit']), s)} on revenue of "
                               f"{fmt_money(t['revenue'], s)} (operating margin {fmt_pct(t['operating_margin'])}; "
                               f"{t['basis_label']}).{cash_view}",
                    "how": "Operating revenue - operating expenses; margin = operating profit / operating revenue. "
                           "Other income (interest, refunds, write-backs), investing (capex, deposits), financing "
                           "and transfers are excluded."})
        rc = d.get("receivables")
        if rc:
            ins.append({"finding": f"{fmt_money(rc['overdue_total'], s)} of invoices are overdue "
                                   f"({fmt_pct(rc['overdue_share_of_monthly_revenue'])} of monthly revenue); customers "
                                   f"take {rc['collection']['average_days_to_collect']} days on average to pay; "
                                   f"{len(rc['stopped_paying'])} customer(s) appear to have stopped paying.",
                        "how": "Invoices linked to ledger receipts by reference; ageing by days past the due date at "
                               "the end of the period."})
        if t["other_income"]:
            ins.append({"finding": f"Other income of {fmt_money(t['other_income'], s)} sits below operating profit "
                                   f"(operating profit + other income = {fmt_money(t['profit_after_other_income'], s)}).",
                        "how": "Sum of entries classed other_income (interest, refunds, reversals, write-backs)."})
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
        if cu["top_customer"] is not None and cu["distinct_customers"] > 1:
            chan = (f" Sales channels ({', '.join(c['name'] for c in cu['channels'])}: "
                    f"{fmt_pct(cu['channel_share'])} of revenue) collect from many customers and are not counted as "
                    "customers." if cu["channels"] else "")
            ins.append({"finding": f"Largest single customer '{cu['top_customer']['name']}' contributed "
                                   f"{fmt_pct(cu['top_share'])} of revenue; the top 5 customers "
                                   f"{fmt_pct(cu['top5_share'])}.{chan}",
                        "how": f"Revenue grouped by payer name taken from the {cu['basis']}; share = payer revenue / "
                               "all operating revenue receipts."})
        if d["anomalies"]:
            hi = sum(a["severity"] == "high" for a in d["anomalies"])
            ins.append({"finding": f"{len(d['anomalies'])} unusual transaction(s) flagged for review, {hi} of "
                                   "them high severity.",
                        "how": "Robust z-score within each category, one-off large payments, duplicates (checked "
                               "against later refunds) and large unclassified items (see table)."})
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
            self.check_close("expense categories reconcile to cash expenses",
                             sum(c["total"] for c in d["expense_categories"]), t["cash"]["expenses"], tol=1.0),
            self.check_close("operating profit = operating revenue - operating expenses", t["revenue"] - t["expenses"], t["operating_profit"],
                             tol=0.05),
            self.check_true("monthly table covers every month", len(d["monthly"]) == len(ctx.months),
                            f"{len(d['monthly'])} rows for {len(ctx.months)} months"),
            *([self.check_close("accrual revenue - increase in receivables = cash revenue",
                                (rc := d["receivables"]["accrual_vs_cash"])["accrual_total"]
                                - rc["change_in_outstanding"], t["cash"]["revenue"], tol=1.0)]
              if d["receivables"] else []),
        ]

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def render_receivables(rc: dict | None, s: str, heading: str = "## Receivables") -> list[str]:
        """Markdown for the receivables analysis; shared with the CFO report."""
        if not rc:
            return []
        av, co = rc["accrual_vs_cash"], rc["collection"]
        L = [heading, "",
             f"From `{rc['file']}` ({rc['documents']} invoices, linked to the cash ledger by reference). Position at "
             f"{rc['as_of']}: **{fmt_money(rc['outstanding_total'], s)} outstanding, of which "
             f"{fmt_money(rc['overdue_total'], s)} is overdue** "
             f"({fmt_pct(rc['overdue_share_of_monthly_revenue'])} of monthly operating revenue of "
             f"{fmt_money(rc['monthly_revenue_reference'], s)}).", ""]
        if rc["risk"]:
            L += [f"**Receivables risk ({rc['risk']['severity'].upper()}):** overdue invoices exceed "
                  f"{fmt_pct(rc['overdue_risk_threshold'], 0)} of monthly operating revenue.", ""]
        L += ["**Ageing** (days past the due date)", "",
              md_table(["Bucket", "Invoices", "Amount"],
                       [(a["bucket"] + ("" if a["bucket"] == "Not yet due" else " days"), a["documents"],
                         fmt_money(a["amount"], s)) for a in rc["ageing"]]
                       + [("**Total outstanding**", sum(a["documents"] for a in rc["ageing"]),
                           f"**{fmt_money(rc['outstanding_total'], s)}**")], "lrr"), "",
              "**Top overdue customers**", "",
              md_table(["Customer", "Overdue", "Invoices", "Oldest (days past due)", "Last payment"],
                       [(r["party"], fmt_money(r["overdue"], s), r["documents_overdue"], r["oldest_days_past_due"],
                         r["last_payment"] or "never") for r in rc["top_overdue"]] or [("(none)", "", "", "", "")],
                       "lrrrl"), "",
              f"**Collection speed:** invoices paid in the period took {co['average_days_to_collect']} days on average "
              f"from invoice to cash (amount-weighted {co['amount_weighted_days_to_collect']}, median "
              f"{co['median_days_to_collect']}, last 6 months {co['average_days_to_collect_last_6m']}); "
              f"{fmt_pct(co['share_paid_after_due_date'], 0)} were paid after the due date, on average "
              f"{co['average_days_late_when_late']} days late.", ""]
        if rc["stopped_paying"]:
            L += [f"**Customers who have stopped paying** ({rc['stopped_paying_rule']}):", "",
                  md_table(["Customer", "Overdue", "Last payment", "Days since"],
                           [(r["party"], fmt_money(r["overdue"], s), r["last_payment"] or "never",
                             r["days_since_last_payment"] if r["days_since_last_payment"] is not None else "-")
                            for r in rc["stopped_paying"]], "lrlr"), ""]
        L += ["**Accrual vs cash revenue**", "",
              md_table(["", "Amount"], [
                  ("Invoiced in the period (accrual)", fmt_money(av["documented_accrual"], s)),
                  ("+ Revenue with no invoice (same on both bases)", fmt_money(av["undocumented_same_both_bases"], s)),
                  ("**= Accrual revenue**", f"**{fmt_money(av['accrual_total'], s)}**"),
                  ("- Increase in receivables (outstanding " + fmt_money(av["opening_outstanding"], s) + " at the "
                   "start, " + fmt_money(av["closing_outstanding"], s) + " at the end)",
                   fmt_money(-av["change_in_outstanding"], s)),
                  ("**= Cash revenue**", f"**{fmt_money(av['cash_total'], s)}**"),
              ], "lr"), "",
              f"Difference {fmt_money(av['difference'], s)}: {av['explanation']} "
              + ("Reconciles exactly." if av["reconciles"] else
                 f"Unexplained gap {fmt_money(av['reconciliation_gap'], s)} - check the invoice file."), ""]
        x = rc["cross_check"]
        if x["paid_in_file_not_in_ledger"] or x["paid_in_ledger_not_in_file"] or x["payment_dates_differ"]:
            L += [f"*Cross-check with the invoice file's own payment dates: {x['paid_in_file_not_in_ledger']} marked "
                  f"paid with no ledger receipt, {x['paid_in_ledger_not_in_file']} paid in the ledger but not marked, "
                  f"{x['payment_dates_differ']} with a different date. The ledger is used.*", ""]
        else:
            L += [f"*Cross-check: the invoice file's payment dates agree with the ledger for all "
                  f"{x['paid_per_ledger']} paid invoices.*", ""]
        return L

    def _render_receivables(self, rc, s):
        return self.render_receivables(rc, s)

    @staticmethod
    def render_unusual(anomalies: list[dict], s: str, n: int = 10) -> list[str]:
        """Top-n unusual transactions table; shared with the CFO report."""
        return [md_table(["#", "Date", "Description", "Amount", "Severity", "Reason"],
                         [(i, a["date"], a["description"][:48], fmt_money(a["amount"], s), a["severity"].upper(),
                           a["reason"]) for i, a in enumerate(anomalies[:n], 1)], "rllrll")]

    def render(self, d: dict, ctx: PipelineContext) -> str:
        s = ctx.sym
        t, p = d["totals"], d["period"]
        L = [f"# Financial Summary - {ctx.config.company_name}", "",
             f"*Agent 1: {self.name} | Period {p['start']} to {p['end']} ({p['months']} months, "
             f"{p['full_months']} full) | All figures computed in Python from validated transactions.*", "",
             "## Headline figures", "",
             f"Reporting basis for profit, margin and growth: **{t['basis_label']}**. Cash flow, burn and runway "
             "are always on a cash basis.", "",
             md_table(["Metric", "Reporting basis", "Cash basis", "How it is calculated"], [
                 ("Operating revenue", fmt_money(t["revenue"], s), fmt_money(t["cash"]["revenue"], s),
                  "Invoices on their issue date (accrual) / operating_revenue receipts (cash)"
                  if t["basis"] == "accrual" else "Sum of operating_revenue entries"),
                 ("Operating expenses", fmt_money(t["expenses"], s), fmt_money(t["cash"]["expenses"], s),
                  "Sum of operating_expense entries"),
                 ("**Operating profit / (loss)**", f"**{fmt_money(t['operating_profit'], s)}**",
                  fmt_money(t["cash"]["operating_profit"], s), "Operating revenue - operating expenses"),
                 ("Operating margin", fmt_pct(t["operating_margin"]), fmt_pct(t["cash"]["operating_margin"]),
                  "Operating profit / operating revenue"),
                 ("Other income", fmt_money(t["other_income"], s), fmt_money(t["other_income"], s),
                  "Interest, refunds, write-backs (other_income); not in operating profit"),
                 ("Operating profit + other income", fmt_money(t["profit_after_other_income"], s),
                  fmt_money(t["cash"]["operating_profit"] + t["other_income"], s), "Before investing and financing"),
                 ("Avg monthly revenue", fmt_money(t["avg_monthly_revenue"], s), "", "Mean over full months"),
                 ("Avg monthly expenses", fmt_money(t["avg_monthly_expenses"], s), "", "Mean over full months"),
             ], "lrrl"), "",
             *self._render_receivables(d["receivables"], s),
             "## Key insights", ""]
        for i in d["insights"]:
            L.append(f"- **{i['finding']}**  \n  *How:* {i['how']}")
        L += ["", "## Monthly trend", "",
              md_table(["Month", "Operating revenue", "Operating expenses", "Operating profit", "Margin",
                        "Rev. growth", "Revenue (cash)", "Op. profit (cash)", "Other income"],
                       [(month_label(m["month"]) + (" (partial)" if m["partial"] else ""),
                         fmt_money(m["revenue"], s), fmt_money(m["expenses"], s), fmt_money(m["operating_profit"], s),
                         fmt_pct(m["operating_margin"]), fmt_pct(m["revenue_growth"], 1, True),
                         fmt_money(m["revenue_cash"], s), fmt_money(m["operating_profit_cash"], s),
                         fmt_money(m["other_income"], s)) for m in d["monthly"]]),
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
              f"Top customers (grouped by {d['customers']['basis']}, {d['customers']['distinct_customers']} "
              f"customers; share of all operating revenue receipts):", "",
              md_table(["Customer", "Revenue", "Share"],
                       [(c["name"], fmt_money(c["total"], s), fmt_pct(c["share"]))
                        for c in d["customers"]["top"]]), "",
              *(["Sales channels (collect from many customers, so not counted as a customer in the concentration "
                 "test):", "",
                 md_table(["Channel", "Revenue", "Share", "Why it is a channel"],
                          [(c["name"], fmt_money(c["total"], s), fmt_pct(c["share"]), c["why"])
                           for c in d["customers"]["channels"]], "lrrl"), ""]
                if d["customers"]["channels"] else []),
              "## Non-operating items (excluded from operating profit)", "",
              md_table(["Item", "Amount"], [
                  *[(f"Other income: {o['category']}", fmt_money(o["total"], s))
                    for o in d["non_operating"]["other_income_lines"]],
                  ("Financing inflows (equity / loans)", fmt_money(d["non_operating"]["financing_inflows"], s)),
                  ("Financing outflows (repayments / distributions)",
                   fmt_money(d["non_operating"]["financing_outflows"], s)),
                  ("Investing outflows (capex, deposits paid)", fmt_money(d["non_operating"]["investing_outflows"], s)),
                  ("Investing inflows (deposits refunded, asset sales)",
                   fmt_money(d["non_operating"]["investing_inflows"], s)),
                  ("Internal transfers ignored (rows)", d["non_operating"]["transfers_excluded"]),
              ]), "", "## Unusual transactions", ""]
        if d["anomalies"]:
            n = d["anomalies"]
            L += [f"{len(n)} flagged: {sum(a['severity'] == 'high' for a in n)} high, "
                  f"{sum(a['severity'] == 'medium' for a in n)} medium, {sum(a['severity'] == 'low' for a in n)} low. "
                  "Top 10 by severity, then amount:", "",
                  *self.render_unusual(n, s), ""]
            if len(n) > 10:
                L.append(f"*{len(n) - 10} more in output/data/financial_summary.json.*")
        else:
            L.append("No unusual transactions detected.")
        L += ["", "## Method notes", "",
              f"- Profit, margin and growth: {d['totals']['basis_label']}. Cash flow, burn and runway are always "
              "cash basis. Deferred revenue and depreciation are not modelled.",
              "- Severity of unusual transactions: HIGH = duplicate payment with no refund, a one-off payment above "
              f"{ctx.config.large_txn_share:.0%} of its month's expenses, or an extreme amount (2x the z-score "
              "cut-off) worth 5%+ of average monthly expenses; MEDIUM = 2%+ of average monthly expenses, or a large "
              "unclassified item; LOW = the rest, refunded duplicates and charges repeated about a year apart.",
              "- Sales channels: a payer pooling on average "
              f"{CHANNEL_MIN_REFS}+ distinct order references a month (or listed in revenue_channels) is a channel, "
              "not a customer.",
              f"- Unusual-size test: modified z-score `0.6745 x (x - median) / MAD` within each category; "
              f"flagged above {ctx.config.anomaly_z_threshold}.",
              f"- One-off test: a single payment above {ctx.config.large_txn_share:.0%} of its month's expenses in "
              "a category active in fewer than half the months.",
              "- Partial months are included in totals but excluded from trend statistics and averages.", ""]
        return "\n".join(L)
