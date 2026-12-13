"""Agent 1 - Financial Data Analyst: revenue, expenses, P&L, categories, monthly trends, unusual transactions."""
from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from ..analytics import below_usual, herfindahl, is_seasonal, same_period_last_year, last_vs_prior, robust_z, robust_z_against, trend_stats
from ..classification import FINANCING, INVESTING, OPERATING_REVENUE, OPEX, OTHER_INCOME, TRANSFER
from ..utils import first_upper, fmt_money, fmt_money_short, fmt_pct, md_table, month_label, payer_name, r2, safe_div
from ..workdays import WorkCalendar
from .base import Agent, Check, PipelineContext


CHANNEL_MIN_REFS = 5        # distinct order / invoice references per active month that mark a sales channel
CHANNEL_MIN_RECEIPTS = 10   # receipts per active month that mark a channel when there are no references
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}
REFUND_WINDOW_DAYS = 180    # a later receipt of the same amount from the same payee within this many days
                            # is treated as the refund of a duplicate payment
PAYEE_HISTORY_MIN = 6       # earlier payments to / from the same party needed to judge a payment against them
PAYEE_HISTORY_WINDOW = 12   # ... the most recent this many EARLIER payments (never later ones)
MIN_DEVIATION = 0.25        # and the payment must be at least this much above their median
SAME_MONTH_TOLERANCE = 0.30  # within +this of the same payee's amount in the same month last year = expected
MIN_SPREAD_SHARE = 0.10     # outlier spread = larger of the robust spread and this share of the median
REPEAT_PERIODS = 2          # a new amount repeated by this many following payments is a recurring cost change
REPEAT_TOLERANCE = 0.10     # ... "repeated" = within this share of the new amount
NEW_PAYEE_GRACE_DAYS = 60   # payees first seen in the opening weeks of the ledger are not "new"
RECURRING_MONTHS = 3          # months in a row with revenue that make a customer recurring
SEASONAL_DROP_SHARE = 0.5     # last year's same-month change at least this share of this year's drop = seasonal
IMMATERIAL_SHARE = 0.01     # an item under this share of average monthly expenses is one severity level lower
REVENUE_DROP_HIGH_SHARE = 0.05
RECV_90_PLUS_SHARE = 0.10        # 90+ days overdue above this share of monthly revenue fires a receivables trigger
RECV_CONCENTRATION_SHARE = 0.50  # one customer owing this share of all overdue invoices fires a trigger   # a stream drop worth this share of the previous month's total revenue is HIGH
SIGNALS = ("size outlier", "new payee", "round amount", "weekend / holiday", "vague description")
IRREGULAR_FALLS = 3          # a stream that fell this far in this many separate periods is irregular by nature ...
IRREGULAR_SHARE = 0.20       # ... when they cover at least this share of its months
PLACEHOLDER_WORDS = {"misc", "miscellaneous", "sundry", "sundries", "various", "unspecified", "general", "other",
                     "others", "tbd", "na"}
GENERIC_WORDS = {"payment", "payments", "paid", "pay", "services", "service", "vendor", "vendors", "expense",
                 "expenses", "charges", "charge", "bill", "transfer", "purchase", "items", "item", "amount", "the",
                 "and", "for", "from", "received", "receipt", "cash", "jan", "feb", "mar", "apr", "may", "jun", "jul",
                 "aug", "sep", "sept", "oct", "nov", "dec", "january", "february", "march", "april", "june", "july",
                 "august", "september", "october", "november", "december"}

_payer_name = payer_name     # kept for callers of the old private name


def _party(desc: str, counterparty: str) -> str:
    """Party key for the anomaly tests: the counterparty as written (IDs such as EMP001 keep people apart),
    else a name taken from the description."""
    cp = str(counterparty or "").strip()
    return cp or payer_name(desc, "")


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", str(text).lower()))



def _vague(description: str, sub_category: str, payee: str, reference: str) -> bool:
    """A description that says nothing about what was bought: a placeholder word (misc, sundry, various ...)
    in the description or sub-category label (ignoring words of the payee's own name), or - with no reference
    ID - no words left once month names and generic words (payment, services, vendor ...) are removed."""
    own = _words(payee)
    words = _words(description) - own
    if words & PLACEHOLDER_WORDS or (_words(sub_category) - own) & PLACEHOLDER_WORDS:
        return True
    informative = [w for w in _words(description) if len(w) >= 3 and w not in GENERIC_WORDS]
    return not informative and not str(reference or "").strip()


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
        basis_label += ctx.rep
        pnl = docs.get("pnl") if basis == "accrual" else None
        if pnl:                     # profit and loss rebuilt from every file, excluding sales tax (vcfo/accrual.py)
            m_rev, m_exp = (pd.Series({pd.Period(m["month"], freq="M"): m[k] for m in pnl["monthly"]})
                            .reindex(months, fill_value=0.0) for k in ("revenue", "expenses"))
            basis_label = pnl["basis_label"]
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
        if pnl:
            sources = [(c["category"], c["std_category"], c["transactions"], c["basis"],
                        pd.Series({pd.Period(k, freq="M"): v for k, v in c["monthly"].items()}))
                       for c in pnl["costs"]]
        else:
            sources = [(cat, g["std_category"].mode().iat[0], len(g), "ledger, when paid",
                        -g.groupby("month")["amount"].sum()) for cat, g in exp.groupby("category")]
        for cat, std, n_tx, how, by_m in sources:
            total = float(by_m.sum())
            series = by_m.reindex(full, fill_value=0.0)
            recent, prior, change = last_vs_prior(series)
            cats.append({"category": cat, "std_category": std, "basis": how,
                         "total": r2(total), "share_of_expenses": r2(safe_div(total, total_exp), 4),
                         "share_of_revenue": r2(safe_div(total, total_rev), 4),
                         "transactions": int(n_tx), "months_active": int((by_m != 0).sum()),
                         "avg_monthly": r2(float(series.sum()) / n_full), "recent_3m_avg": r2(recent),
                         "prior_3m_avg": r2(prior), "recent_change": r2(change, 4),
                         "same_period_last_year": (ly := same_period_last_year(series)),
                         "seasonal": is_seasonal(change, ly),
                         "monthly": {str(k): r2(v) for k, v in series.items()}})
        cats.sort(key=lambda c: -c["total"])

        # -- revenue streams & customer concentration
        if pnl:
            streams = [{"category": x["stream"], "total": x["total"], "share": r2(safe_div(x["total"], total_rev), 4)}
                       for x in pnl["streams"]]
        elif basis == "accrual" and recv:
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

        channel_names = {c["name"] for c in customers["channels"]}
        if pnl:
            channel_names |= set(pnl["ledger_channels"]) | set(pnl["channels"])
            customers = self._customers_accrual(pd.DataFrame(pnl["revenue_lines"]), pnl["channels"], channel_names)
        anomalies, cleared, cost_changes = self._anomalies(tx, m_exp_cash, months, cfg, ctx.sym, channel_names)
        lines, line_basis = self._revenue_lines(rev, recv if basis == "accrual" else None, pnl)
        line_basis = line_basis.replace("before sales tax", f"before {ctx.tax_name}") if pnl else line_basis + ctx.incl
        revenue_drops, seasonal_drops = self._revenue_drops(lines, line_basis, full, m_rev, channel_names,
                                                            cfg.revenue_drop_z_threshold, ctx.sym,
                                                            cfg.stream_drop_share, (pnl or {}).get("weekly") or {})
        customer_losses = self._customer_losses(lines, line_basis, full, channel_names, cfg.customer_loss_share,
                                                cfg.revenue_drop_z_threshold)

        data = {
            "period": {"start": ctx.validation.date_start, "end": ctx.validation.date_end,
                       "months": len(months), "full_months": len(full),
                       "partial_months": ctx.validation.partial_months},
            "totals": {"basis": basis, "basis_label": basis_label, "reporting_tax": ctx.rep, "cash_tax": ctx.incl,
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
            "anomalies_cleared": cleared,
            "recurring_cost_changes": cost_changes,
            "revenue_drops": revenue_drops,
            "revenue_drops_seasonal": seasonal_drops,
            "customer_losses": customer_losses,
            "receivables": self._receivables(recv, m_rev * (1 + pnl["sales_tax_rate"]) if pnl else m_rev, full, cfg,
                                             ctx.sym, bool(pnl and pnl["sales_tax_rate"]), ctx.incl, ctx.tax_name),
            "payables": {**payb, "tax": ctx.incl} if payb else payb,
            "pnl": ({k: v for k, v in pnl.items() if k not in ("revenue_lines", "streams", "costs", "monthly", "weekly")}
                    if pnl else None),
            "working_capital": docs.get("working_capital") or [],
            "cross_checks": docs.get("findings") or [],
            "files_used": docs.get("files_used") or {},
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
            refs = g.loc[g["reference_id"].fillna("") != "", "reference_id"] if "reference_id" in g else pd.Series(dtype=str)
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
    def _customers_accrual(lines: pd.DataFrame, channels: dict[str, str], known: set) -> dict[str, Any]:
        """Revenue concentration from the rebuilt profit and loss: invoice customers by name; marketplaces, online
        orders and other pooled receipts are channels."""
        by = lines.groupby("party")["amount"].sum().sort_values(ascending=False)
        total = float(by.sum())
        chan = [p for p in by.index if p in channels or p in known]
        named = by.drop(chan)
        named = named[named > 0]
        return {"basis": "invoice customer names", "distinct_sources": int(len(by)), "distinct_customers": int(len(named)),
                "channels": [{"name": k, "total": r2(float(by[k])), "share": r2(safe_div(float(by[k]), total), 4),
                              "why": channels.get(k, "pools many orders")} for k in chan],
                "channel_share": r2(safe_div(float(by[chan].sum()), total), 4) if chan else 0.0,
                "top": [{"name": k, "total": r2(float(v)), "share": r2(safe_div(float(v), total), 4)}
                        for k, v in named.head(10).items()],
                "top_customer": ({"name": named.index[0], "total": r2(float(named.iloc[0])),
                                  "share": r2(safe_div(float(named.iloc[0]), total), 4)} if len(named) else None),
                "top_share": r2(safe_div(float(named.iloc[0]), total), 4) if len(named) else None,
                "top5_share": r2(safe_div(float(named.head(5).sum()), total), 4) if len(named) else None,
                "hhi": r2(herfindahl(named / named.sum()), 4) if len(named) else None,
                "share_denominator": "all operating revenue (reporting basis), channels included"}

    @staticmethod
    def _receivables(recv: dict | None, m_rev: pd.Series, full, cfg, sym: str = "",
                     tax_included: bool = False, incl: str = "", tax_name: str = "sales tax") -> dict | None:
        """Receivables analysis from the invoice documents plus the overdue-vs-revenue risk test. Invoices include
        sales tax, so m_rev must too."""
        if not recv:
            return None
        recent = full[-3:]
        monthly_rev = float(m_rev.reindex(recent).mean()) if len(recent) else float(m_rev.mean())
        share = safe_div(recv["overdue_total"], monthly_rev)
        limit = cfg.receivables_overdue_risk_share
        b90 = next((a["amount"] for a in recv["ageing"] if a["bucket"] == "90+"), 0.0)
        top = recv["top_overdue"][0] if recv["top_overdue"] else None
        top_share = safe_div(top["overdue"], recv["overdue_total"]) if top else None
        stopped_amt = sum(r["overdue"] for r in recv["stopped_paying"])
        triggers = [
            {"trigger": "share of revenue", "fired": bool(share is not None and share > limit),
             "value": r2(share, 4), "threshold": limit,
             "detail": f"overdue = {fmt_pct(share)} of monthly {f'revenue incl. {tax_name}' if tax_included else 'operating revenue' + incl} "
                       f"(threshold {fmt_pct(limit, 0)})"},
            {"trigger": "90+ days", "fired": bool(monthly_rev > 0 and b90 > RECV_90_PLUS_SHARE * monthly_rev),
             "value": r2(b90), "threshold": r2(RECV_90_PLUS_SHARE * monthly_rev),
             "detail": f"{fmt_money(b90, sym)} more than 90 days past due (threshold {fmt_pct(RECV_90_PLUS_SHARE, 0)} "
                       "of monthly revenue)"},
            {"trigger": "concentration", "fired": bool(top_share is not None and top_share >= RECV_CONCENTRATION_SHARE),
             "value": r2(top_share, 4), "threshold": RECV_CONCENTRATION_SHARE,
             "detail": (f"largest overdue customer {top['party']} owes {fmt_pct(top_share)} of all overdue invoices "
                        f"(threshold {fmt_pct(RECV_CONCENTRATION_SHARE, 0)})") if top else "no overdue customers"},
            {"trigger": "stopped paying", "fired": bool(recv["stopped_paying"]),
             "value": len(recv["stopped_paying"]), "threshold": 1,
             "detail": f"{len(recv['stopped_paying'])} customer(s) stopped paying, owing {fmt_money(stopped_amt, sym)}"},
        ]
        fired = [t["trigger"] for t in triggers if t["fired"]]
        risk = None
        if fired:
            if "share of revenue" in fired and share > 2 * limit or len(fired) >= 3:
                sev = "high"
            else:
                sev = "medium"
            risk = {"severity": sev, "overdue": recv["overdue_total"], "share_of_monthly_revenue": r2(share, 4),
                    "threshold": limit, "triggers_fired": fired,
                    "severity_rule": "HIGH when overdue exceeds twice the share-of-revenue threshold or 3+ triggers "
                                     "fire; otherwise MEDIUM"}
        return {**recv, "monthly_revenue_reference": r2(monthly_rev), "triggers": triggers,
                "monthly_revenue_reference_basis": "average operating revenue of the last 3 full months "
                                                   "(reporting basis)"
                                                   + (f", with {tax_name} added back because invoices include it"
                                                      if tax_included else ""),
                "monthly_revenue_label": f"monthly revenue incl. {tax_name}" if tax_included else "monthly revenue" + incl, "tax": incl,
                "overdue_share_of_monthly_revenue": r2(share, 4), "overdue_risk_threshold": limit,
                "risk": risk}

    def _anomalies(self, tx: pd.DataFrame, m_exp: pd.Series, months, cfg, sym: str = "",
                   channels: set | None = None) -> tuple[list, list]:
        """Unusual transactions, judged by independent warning signs.

        Candidates come from four tests: a size outlier (against the payee's own earlier payments, or, for a
        rare outgoing payee, against its category; a one-off payment that is a large share of its month), an
        exact duplicate, or a large unclassified row. Incoming money is only ever compared with the same
        customer's own history (sales channels pool many customers, so they have no such history). Planned and periodic spend (events, annual licences, renewals, insurance, audit)
        is compared with the same payee / sub-category in earlier periods and is expected unless it exceeds that
        history. Severity = the number of independent signals (size outlier, new payee, round amount, weekend,
        vague description): two or more = HIGH, one = MEDIUM, none = LOW; a single extreme size outlier
        (robust z above extreme_z_threshold) is HIGH on its own. Duplicates keep their own rule (HIGH
        unless refunded)."""
        z_thr, big_share, tol = cfg.anomaly_z_threshold, cfg.large_txn_share, cfg.planned_growth_tolerance
        planned_keys = [str(k).strip().lower() for k in (cfg.planned_subcategories or []) if str(k).strip()]
        size: dict[int, list[tuple[str, float]]] = {}
        kinds: dict[int, set] = {}
        extreme: dict[int, str] = {}        # size outliers extreme enough to be HIGH on their own
        level: dict[int, tuple[float, str]] = {}    # size outlier -> (median it was compared with, what)
        ext_thr, round_min = cfg.extreme_z_threshold, cfg.round_amount_min
        calendar = cfg.calendar() if hasattr(cfg, "calendar") else WorkCalendar()
        round_words = [str(w).strip().lower() for w in (cfg.round_normal_categories or []) if str(w).strip()]

        def add_size(idx: int, reason: str, score: float, kind: str = "size") -> None:
            size.setdefault(idx, []).append((reason, score))
            kinds.setdefault(idx, set()).add(kind)

        op = tx[tx["flow"].isin([OPERATING_REVENUE, OPEX])]
        channels = channels or set()
        op = op.assign(payee=[_party(d, c) for d, c in zip(op["description"], op["counterparty"])],
                       sub=op["sub_category"].fillna("").astype(str).str.strip())
        is_channel = pd.Series([payer_name(d, c) in channels or str(c).strip() in channels
                                for d, c in zip(op["description"], op["counterparty"])], index=op.index)

        # 1a. a party with enough earlier payments (same category and sub-category) is compared with its OWN
        #     earlier payments only - never later ones. A payment in line with the one just before it continues
        #     the level that payment set (a price rise is flagged once, when it first appears). This is the only
        #     size test for incoming money: a receipt is unusual only for that customer; channels are skipped.
        sized = op[~((op["amount"] > 0) & is_channel)].sort_values("date", kind="stable")
        for (_cat, _sub, payee), g in sized.groupby(["category", "sub", "payee"]):
            amounts = g["amount"].abs().to_numpy(dtype=float)
            for k in range(PAYEE_HISTORY_MIN, len(g)):
                ref = amounts[max(0, k - PAYEE_HISTORY_WINDOW):k]
                x, med = amounts[k], float(np.median(ref))
                last = amounts[k - 1]
                if last > 0 and abs(x - last) / last < MIN_DEVIATION:
                    continue
                zi = robust_z_against(x, ref, MIN_SPREAD_SHARE)
                if zi > z_thr and med > 0 and (x - med) / med >= MIN_DEVIATION:
                    who = "customer" if g["amount"].iat[k] > 0 else "payee"
                    add_size(g.index[k], f"size outlier: {zi:.1f} robust std-devs above this {who}'s {len(ref)} "
                                         f"earlier payments (median {fmt_money(med, sym)})", min(float(zi), 99.0))
                    level[g.index[k]] = (med, f"this {who}'s {len(ref)} earlier payments")
                    if zi > ext_thr:
                        extreme[g.index[k]] = f"robust z {zi:.1f} > {ext_thr:g}"
        # 1b. the first payment to a payee (no history of its own) is compared with the EARLIER payments in its
        #     category; the payee's next payments wait until it has PAYEE_HISTORY_MIN of its own
        exp_op = op[op["flow"] == OPEX]
        prior = (exp_op.sort_values("date", kind="stable").groupby(["category", "sub", "payee"]).cumcount()
                 .reindex(exp_op.index))
        for cat, g in exp_op.sort_values("date", kind="stable").groupby("category"):
            amounts = g["amount"].abs().to_numpy(dtype=float)
            dates = g["date"].to_numpy()
            for k, idx in enumerate(g.index):
                ref = amounts[dates < dates[k]]
                if len(ref) < 5 or prior[idx] > 0 or idx in size:
                    continue
                med = float(np.median(ref))
                zi = robust_z_against(amounts[k], ref, MIN_SPREAD_SHARE)
                if zi > z_thr and med > 0 and (amounts[k] - med) / med >= MIN_DEVIATION:
                    add_size(idx, f"size outlier: {zi:.1f} robust std-devs above the {len(ref)} earlier '{cat}' "
                                  f"payments (median {fmt_money(med, sym)})", float(zi))
                    level[idx] = (med, f"the {len(ref)} earlier '{cat}' payments")
                    if zi > ext_thr:
                        extreme[idx] = f"robust z {zi:.1f} > {ext_thr:g}"
        # 1c. an outgoing size outlier whose new amount repeats in the next REPEAT_PERIODS payments to the same
        #     payee is a recurring cost change (a new price or level), reported once and not as an anomaly
        cost_changes: list[dict] = []
        seq = exp_op.sort_values("date", kind="stable").groupby(["category", "sub", "payee"])
        nxt = {i: g.index[k + 1:k + 1 + REPEAT_PERIODS] for _, g in seq for k, i in enumerate(g.index)}
        for idx in [i for i in list(size) if i in level and i in exp_op.index]:
            follow = exp_op.loc[nxt.get(idx, []), "amount"].abs().to_numpy(dtype=float)
            x = abs(float(exp_op.at[idx, "amount"]))
            if len(follow) < REPEAT_PERIODS or not all(abs(f - x) / x <= REPEAT_TOLERANCE for f in follow):
                continue
            r, (med, what) = exp_op.loc[idx], level[idx]
            new_hire = prior[idx] == 0 and bool(r.get("linked_file"))     # a known payee's first payment, e.g. a joiner
            if not new_hire:
                cost_changes.append({"date": str(r["date"].date()), "description": r["description"],
                                 "category": r["category"], "sub_category": r["sub"], "payee": r["payee"],
                                 "previous_level": r2(med), "compared_with": what, "new_amount": r2(x),
                                 "change": r2(x - med), "change_pct": r2(safe_div(x - med, med), 4),
                                 "repeated_by": [r2(f) for f in follow],
                                 "source": f"{r['source']} row {r['source_row']}"})
            del size[idx]
            kinds[idx].discard("size")
            extreme.pop(idx, None)
        # 2. large one-off payment: big share of its month's expenses in a non-recurring category
        exp = tx[tx["flow"] == OPEX]
        active = exp.groupby("category")["month"].nunique()
        for idx, r in exp.iterrows():
            month_total = float(m_exp.get(r["month"], 0.0))
            if month_total <= 0:
                continue
            share = -r["amount"] / month_total
            if share > big_share and active.get(r["category"], 0) < max(2, 0.5 * len(months)):
                add_size(idx, f"size outlier: one-off payment = {share:.0%} of {month_label(r['month'])} "
                              f"expenses in a non-recurring category", 3.0 + share * 5, "one-off")

        # 2a. same month last year: with 12+ months of the payee's (or customer's) history, a payment within
        #     +SAME_MONTH_TOLERANCE of what the same payee was paid in the same month a year earlier (scaled by
        #     any recurring cost change recorded in between) is expected, not flagged. Festivals move between
        #     months, so the largest single payment one month either side of it counts as well
        cleared: list[dict] = []
        grp_cols = ["category", "sub", "payee"]
        first_month = op.groupby(grp_cols)["month"].transform("min")
        month_paid = op.groupby(grp_cols + ["month"])["amount"].sum().abs()
        largest = op.assign(a=op["amount"].abs()).groupby(grp_cols + ["month"])["a"].max()
        for idx in [i for i in list(size) if i in op.index]:
            r = op.loc[idx]
            paid_word = "received from" if r["amount"] > 0 else "paid to"
            ly = r["month"] - 12
            if first_month[idx] > ly:
                continue                                # less than 12 months of this payee's history
            key = (r["category"], r["sub"], r["payee"])
            when, base = max(((m, float((month_paid if m == ly else largest).get(key + (m,), 0.0)))
                              for m in (ly, ly - 1, ly + 1)), key=lambda t: t[1])
            if base <= 0:
                continue                                # nothing paid to this payee around that month last year
            ly_end = ly.to_timestamp(how="end")
            steps = [c for c in cost_changes
                     if (c["category"], c["sub_category"], c["payee"]) == key
                     and ly_end < pd.Timestamp(c["date"]) <= r["date"]]
            adjusted = base
            for c in steps:
                adjusted *= c["new_amount"] / c["previous_level"] if c["previous_level"] else 1.0
            x = abs(float(r["amount"]))
            if x > adjusted * (1 + SAME_MONTH_TOLERANCE):
                continue
            cleared.append({"date": str(r["date"].date()), "description": r["description"],
                            "category": r["category"], "sub_category": r["sub"], "amount": r2(float(r["amount"])),
                            "planned": False, "same_month_last_year": r2(base), "expected_after_cost_changes":
                            r2(adjusted),
                            "why": f"same {'month' if when == ly else 'season'} last year: {fmt_money(base, sym)} {paid_word} {r['payee']} in "
                                   f"{month_label(when)}"
                                   + (f", {fmt_money(adjusted, sym)} after {len(steps)} recorded cost change(s)"
                                      if steps else "")
                                   + f"; this payment is {fmt_pct(x / adjusted - 1, 0, True)} "
                                   f"(within {fmt_pct(SAME_MONTH_TOLERANCE, 0, True)})"})
            del size[idx]
            kinds[idx].discard("size")
            kinds[idx].discard("one-off")
            extreme.pop(idx, None)

        # 2b. planned / periodic spend is judged against its own history, not against everyday payments
        def label_group(r) -> tuple:
            return (r["category"], r["sub"]) if r["sub"] else (r["category"], "payee:" + r["payee"])

        group_key = pd.Series([label_group(r) for _, r in exp_op.iterrows()], index=exp_op.index, dtype=object)
        group_months = exp_op.groupby(group_key)["month"].nunique()
        periodic_max = max(2, int(np.ceil(len(months) / 6)))     # active in at most ~2 months a year
        # every planned / periodic payment is checked (not only size candidates): a payee with too few earlier
        # payments for the size test can still exceed its sub-category's history
        for idx in exp_op.index:
            r = exp_op.loc[idx]
            label = (r["sub"] or r["category"]).lower()
            planned = any(k in label for k in planned_keys)
            periodic = group_months.get(group_key[idx], 0) <= periodic_max
            if not (planned or periodic):
                continue
            candidate = idx in size
            extreme.pop(idx, None)              # judged against its own history instead
            same = (exp_op["category"] == r["category"]) & (
                (exp_op["sub"] == r["sub"]) if r["sub"] else (exp_op["payee"] == r["payee"]))
            ref = exp_op[same & (exp_op["date"] < r["date"])]
            what = f"'{r['sub']}'" if r["sub"] else r["payee"]
            x = abs(float(r["amount"]))
            base = {"date": str(r["date"].date()), "description": r["description"], "category": r["category"],
                    "sub_category": r["sub"], "amount": r2(float(r["amount"])), "planned": planned}
            if len(ref):
                top_i = ref["amount"].abs().idxmax()
                top, top_date = abs(float(ref.at[top_i, "amount"])), str(ref.at[top_i, "date"].date())
                rise = x / top - 1 if top > 0 else float("inf")
                if rise <= tol and not candidate:
                    continue
                if rise <= tol:
                    cleared.append({**base, "why": f"in line with its own history: the largest earlier {what} "
                                                   f"payment was {fmt_money(top, sym)} on {top_date} "
                                                   f"({fmt_pct(rise, 0, True)})"})
                    del size[idx]
                    kinds[idx].discard("size")
                    kinds[idx].discard("one-off")
                else:
                    size[idx] = [(f"size outlier: {fmt_pct(rise, 0)} above the largest earlier {what} payment "
                                  f"({fmt_money(top, sym)} on {top_date}; expected up to "
                                  f"{fmt_pct(tol, 0, True)} for {'planned' if planned else 'periodic'} spend)",
                                  3.0 + rise)]
                    kinds.setdefault(idx, set()).add("size")
            elif planned and candidate:
                cleared.append({**base, "why": f"first payment in a planned sub-category ({what}); nothing "
                                               "earlier to compare with"})
                del size[idx]
                kinds[idx].discard("size")
                kinds[idx].discard("one-off")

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
            kinds.setdefault(idx, set()).add("duplicate")
        # 4. large rows that matched no category rule
        unclassified: set = set()
        if len(op) >= 10:
            p95 = float(op["amount"].abs().quantile(0.95))
            unclassified = set(op.index[(op["classified_by"] == "direction-fallback") & (op["amount"].abs() >= p95)])
            for idx in unclassified:
                kinds.setdefault(idx, set()).add("unclassified")

        # ---- independent warning signs for every candidate
        payee_all = pd.Series([_party(d, c) for d, c in zip(tx["description"], tx["counterparty"])],
                              index=tx.index)
        first_seen = tx["date"].groupby(payee_all).min()
        new_after = tx["date"].min() + pd.Timedelta(days=NEW_PAYEE_GRACE_DAYS)
        full_opex = m_exp[m_exp > 0]
        avg_opex = float(full_opex.mean()) if len(full_opex) else 0.0
        found: list[dict] = []
        for idx in set(size) | set(dup_info) | unclassified:
            r = tx.loc[idx]
            payee = payee_all[idx]
            sub = str(r.get("sub_category", "") or "").strip()
            planned = any(k in (sub or r["category"]).lower() for k in planned_keys)
            reasons, signals = [], []
            if idx in size:
                signals.append("size outlier")
                reasons += [s for s, _ in size[idx]]
            if r["date"] >= new_after and r["date"] <= first_seen[payee]:
                signals.append("new payee")
                reasons.append(f"new payee: first payment {'from' if r['amount'] > 0 else 'to'} {payee} in the "
                               "ledger")
            # round = a multiple of round_amount_min, the same rule for every payee - except in categories where
            # round amounts are normal (rent, events, insurance, salaries), matched on the structured labels
            labels = f"{r['category']} {sub}".lower()
            round_normal = any(re.search(r"\b" + re.escape(w), labels) for w in round_words)
            if (not round_normal and abs(float(r["amount"])) >= round_min
                    and abs(float(r["amount"])) % round_min == 0):
                signals.append("round amount")
                reasons.append(f"round amount: a multiple of {fmt_money(round_min, sym)}")
            off = calendar.day_off(r["date"])
            if off:
                signals.append(off[0])
                reasons.append(f"{off[0]}: dated on {'a ' if off[0] == 'weekend' else ''}{off[1]}")
            if _vague(r["description"], sub, payee, r.get("reference_id", "")):
                signals.append("vague description")
                reasons.append(f"vague description: '{r['description']}' does not say what was bought")
            if idx in dup_info:
                d = dup_info[idx]
                reasons.insert(0, "possible duplicate: same date, amount, description and category as another row"
                               + (f"; refunded on {d['refunded']['date']} ({d['refunded']['source']})"
                                  if d["refunded"] else "; no refund found in the ledger"))
            if idx in unclassified:
                reasons.append("large transaction that matched no category rule - verify what it is")

            n = len(signals)
            materiality = abs(float(r["amount"])) / avg_opex if avg_opex else 0.0
            if idx in dup_info:
                sev = "low" if dup_info[idx]["refunded"] else "high"
            else:
                sev = "high" if n >= 2 or idx in extreme else "medium" if n == 1 else "low"
                if idx in extreme and n < 2:
                    reasons.append(f"extreme size outlier ({extreme[idx]}): HIGH on its own")
                if avg_opex and materiality < IMMATERIAL_SHARE and sev != "low":
                    sev = "medium" if sev == "high" else "low"
                    reasons.append(f"immaterial: under {IMMATERIAL_SHARE:.0%} of average monthly expenses, so one "
                                   "severity level lower")
                if idx in unclassified and sev == "low":
                    sev = "medium"
            score = max([s for _, s in size.get(idx, [])] + [3.0 if idx in dup_info else 2.0])
            found.append({"date": str(r["date"].date()), "description": r["description"],
                          "category": r["category"], "amount": r2(float(r["amount"])),
                          "source": f"{r['source']} row {r['source_row']}",
                          "severity": sev, "signals": signals, "signal_count": n,
                          "extreme": extreme.get(idx),
                          "materiality": r2(materiality, 4),
                          "score": r2(score), "reason": "; ".join(reasons),
                          **({"duplicate": dup_info[idx]} if idx in dup_info else {})})
        found.sort(key=lambda a: (SEVERITY_ORDER[a["severity"]], -a["signal_count"], -abs(a["amount"]),
                                  -a["score"]))
        cleared.sort(key=lambda c: -abs(c["amount"]))
        cost_changes.sort(key=lambda c: c["date"])
        return found[:100], cleared, cost_changes

    @staticmethod
    def _revenue_lines(rev: pd.DataFrame, recv: dict | None, pnl: dict | None = None) -> tuple[pd.DataFrame, str]:
        """Revenue by month, stream and payer on the reporting basis: invoices on their issue date when receivables
        documents exist (items with no invoice when paid), otherwise ledger receipts."""
        if pnl:
            return pd.DataFrame(pnl["revenue_lines"]), "accrual, before sales tax (invoice, order and settlement dates)"
        if recv and recv.get("revenue_lines"):
            return pd.DataFrame(recv["revenue_lines"]), "accrual (invoice issue dates; items with no invoice when paid)"
        return (pd.DataFrame({"month": rev["month"].astype(str), "stream": rev["category"],
                              "party": [payer_name(d, c) for d, c in zip(rev["description"], rev["counterparty"])],
                              "amount": rev["amount"]}), "cash (ledger receipts)")

    @staticmethod
    def _customer_losses(lines: pd.DataFrame, basis: str, full, channels: set, share: float,
                         z_thr: float = 3.0) -> dict | None:
        """Revenue lost from each recurring customer, every month - whether or not total revenue fell.

        A recurring customer had revenue in each of the RECURRING_MONTHS months up to the previous month; recurring
        revenue is their revenue in the previous month. Sales channels are not customers. A loss is the fall in
        one customer's revenue (all streams) from the previous month: churned if nothing this month, else
        downgraded. A single loss above `share` of the previous month's recurring revenue is flagged. A month is
        also flagged when its total revenue lost to churn (as a share of recurring revenue) is a robust outlier
        among all months (robust z >= z_thr), even if no single customer passes `share`."""
        fm = [str(m) for m in full]
        if lines.empty or len(fm) < RECURRING_MONTHS + 1:
            return None
        by = (lines[~lines["party"].isin(channels)]
              .pivot_table(index="party", columns="month", values="amount", aggfunc="sum")
              .reindex(columns=fm).fillna(0.0))
        total = lines.groupby("month")["amount"].sum().reindex(fm).fillna(0.0)
        months_out, flagged = [], []
        for k in range(RECURRING_MONTHS, len(fm)):
            m0, m1 = fm[k - 1], fm[k]
            rec = (by[fm[k - RECURRING_MONTHS:k]] > 0).all(axis=1)
            base = float(by.loc[rec, m0].sum())
            losses = []
            for party in by.index[rec]:
                p0, p1 = float(by.at[party, m0]), float(by.at[party, m1])
                if p1 >= p0:
                    continue
                sh = safe_div(p0 - p1, base)
                row = {"month": m1, "customer": party, "previous": r2(p0), "current": r2(p1), "lost": r2(p0 - p1),
                       "kind": "churned" if p1 <= 0 else "downgraded", "share_of_recurring": r2(sh, 4),
                       "flagged": bool(sh is not None and sh > share)}
                losses.append(row)
                if row["flagged"]:
                    flagged.append({**row, "total_revenue_change": r2(float(total[m1] - total[m0]))})
            losses.sort(key=lambda r: -r["lost"])
            months_out.append({"month": m1, "recurring_revenue_previous": r2(base),
                               "total_revenue_change": r2(float(total[m1] - total[m0])),
                               "customers_lost_revenue": len(losses),
                               "churned": sum(r["kind"] == "churned" for r in losses),
                               "lost_total": r2(sum(r["lost"] for r in losses)),
                               "flagged": sum(r["flagged"] for r in losses), "losses": losses})
        flagged.sort(key=lambda r: -r["share_of_recurring"])
        # months whose total churn is a robust outlier (share of recurring revenue, so growth does not inflate it)
        for m in months_out:
            m["churned_total"] = r2(sum(r["lost"] for r in m["losses"] if r["kind"] == "churned"))
            m["churn_share"] = r2(safe_div(m["churned_total"], m["recurring_revenue_previous"]) or 0.0, 4)
        shares = np.array([m["churn_share"] for m in months_out], dtype=float)
        zs = robust_z(shares) if len(shares) >= 6 else np.zeros(len(shares))
        churn_months = []
        for m, zi in zip(months_out, zs):
            m["churn_z"] = r2(float(zi))
            m["churn_month_outlier"] = bool(m["churned_total"] > 0 and zi >= z_thr)
            if m["churn_month_outlier"]:
                churn_months.append({"month": m["month"], "churned_total": m["churned_total"],
                                     "churn_share": m["churn_share"], "robust_z": m["churn_z"],
                                     "customers": [r["customer"] for r in m["losses"] if r["kind"] == "churned"],
                                     "single_loss_flagged": m["flagged"] > 0,
                                     "total_revenue_change": m["total_revenue_change"]})
        return {"churn_months_flagged": churn_months,
                "churn_month_rule": f"total revenue lost to churn as a share of recurring revenue, robust z >= "
                                    f"{z_thr:g} against all months (median {fmt_pct(float(np.median(shares)), 1) if len(shares) else '-'}); "
                                    "flagged even if no single customer passes the per-customer threshold","basis": basis, "threshold_share": share, "by_month": months_out, "flagged": flagged,
                "flagged_while_revenue_rose": sum(1 for r in flagged if r["total_revenue_change"] > 0),
                "rule": f"recurring customer = revenue in each of the {RECURRING_MONTHS} months up to the previous "
                        "month (sales channels excluded); loss = fall in that customer's revenue from the previous "
                        f"month, reported every month; flagged when one loss is above {share:.0%} of the previous "
                        "month's recurring revenue, whether or not total revenue fell"}

    def _revenue_drops(self, lines: pd.DataFrame, basis: str, full, m_rev: pd.Series, channels: set,
                       z_thr: float, sym: str = "", fall_share: float = 0.25,
                       weekly: dict | None = None) -> tuple[list[dict], list[dict]]:
        """Revenue drops in every stream, and in every sales channel inside a stream, whether or not any customer
        churned. Two tests, either is enough:
          sudden fall  the month-on-month change is a robust outlier (below);
          below usual  revenue is at least fall_share below the median of the 3 months before, and at least
                       fall_share below what the rest of the business did over the same months. This finds a
                       collapse in a volatile stream, and leaves out a slow month the whole business shared.

        A stream's monthly change (in %) is scored with a robust z-score against all its other monthly changes;
        a change at or below -z_thr is a drop. Uses the reporting basis: invoices on their issue date when
        receivables documents exist (cash receipts move with payment timing), otherwise ledger receipts. The
        change is split by payer: customers who churned (revenue last month, none this month), customers who
        paid less, sales channels that fell, and growth elsewhere that partly offset the drop. With 12+ months of
        data each drop is compared with the same month last year: when last year's change into that month fell
        at least half as much, the drop is seasonal and is listed separately, not flagged."""
        fm = [str(m) for m in full]
        if lines.empty or len(fm) < 7:
            return [], []
        out, seasonal = [], []
        all_rev = lines.groupby("month")["amount"].sum().reindex(fm).fillna(0.0).to_numpy(dtype=float)
        units = []
        for stream, g in lines.groupby("stream"):
            units.append((stream, None, g))
            if g["party"].nunique() > 1:
                units += [(stream, p, g[g["party"] == p]) for p in sorted(set(g["party"]) & channels)]
        for stream, channel, g in units:
            by = (g.pivot_table(index="party", columns="month", values="amount", aggfunc="sum")
                  .reindex(columns=fm).fillna(0.0))
            x = by.sum(axis=0).to_numpy(dtype=float)
            prev, cur = x[:-1], x[1:]
            ok = prev > 0
            if ok.sum() < 6:
                continue
            label = channel or stream
            usual, below = below_usual(x, all_rev - x, all_rev, fall_share)
            pct = np.where(ok, (cur - prev) / np.where(ok, prev, 1.0), np.nan)
            z = np.full(len(pct), np.nan)
            z[ok] = robust_z(pct[ok])
            typical = float(np.median(pct[ok]))
            sudden = ok & (np.nan_to_num(z, nan=0.0) <= -z_thr) & (np.nan_to_num(pct, nan=0.0) < 0)
            gaps = np.where(usual > 0, x / np.where(usual > 0, usual, 1.0) - 1, 0.0)
            low = gaps <= -fall_share
            falls = int((low[1:] & ~low[:-1]).sum())            # separate periods, not months
            irregular = falls >= IRREGULAR_FALLS and low[3:].mean() >= IRREGULAR_SHARE
            for k in np.where(sudden | below[1:])[0]:
                m0, m1 = fm[k], fm[k + 1]
                if not sudden[k] and k > 0 and below[k]:
                    continue                            # the same dip going on: reported once, from its first month
                if channel and any(y["stream"] == stream and y["month"] == m1 for y in out):
                    continue                            # already reported for the stream, with this channel named
                if not sudden[k] and irregular and gaps[k + 1] > np.delete(gaps, k + 1).min() - fall_share:
                    seasonal.append({"stream": label, "month": m1, "change": r2(float(cur[k] - prev[k])),
                                     "change_pct": r2(pct[k], 4), "robust_z": r2(z[k]), "same_month_last_year": None,
                                     "why": f"irregular by nature: {fmt_pct(fall_share, 0)} or more below its previous 3 "
                                            f"months in {falls} separate periods"})
                    continue
                if not sudden[k] and k + 1 >= 12 and usual[k + 1 - 12] > 0:
                    gap, gap_ly = x[k + 1] / usual[k + 1] - 1, x[k + 1 - 12] / usual[k + 1 - 12] - 1
                    if gap_ly <= gap * SEASONAL_DROP_SHARE:
                        seasonal.append({"stream": label, "month": m1, "change": r2(float(cur[k] - prev[k])),
                                         "change_pct": r2(pct[k], 4), "robust_z": r2(z[k]), "same_month_last_year":
                                         {"month": fm[k + 1 - 12], "change_pct": r2(gap_ly, 4)},
                                         "why": f"seasonal: {month_label(fm[k + 1 - 12])} was also "
                                                f"{fmt_pct(gap_ly, 0, True)} against its previous 3 months"})
                        continue
                ly = float(pct[k - 12]) if k >= 12 and ok[k - 12] else None
                same_month = ({"month": fm[k + 1 - 12], "change_pct": r2(ly, 4)} if ly is not None else None)
                if sudden[k] and ly is not None and ly <= pct[k] * SEASONAL_DROP_SHARE:
                    seasonal.append({"stream": label, "month": m1, "change": r2(float(cur[k] - prev[k])),
                                     "change_pct": r2(pct[k], 4), "robust_z": r2(z[k]),
                                     "same_month_last_year": same_month,
                                     "why": f"seasonal: {month_label(fm[k + 1 - 12])} also moved "
                                            f"{fmt_pct(ly, 1, True)} (this year {fmt_pct(pct[k], 1, True)})"})
                    continue
                d = by[m1] - by[m0]
                later = by[fm[k + 2:]] if k + 2 < len(fm) else by.iloc[:, 0:0]
                churn, contract, chan = [], [], []
                for party, delta in d[d < 0].sort_values().items():
                    p0, p1 = float(by.at[party, m0]), float(by.at[party, m1])
                    if party in channels:
                        chan.append({"channel": party, "previous": r2(p0), "current": r2(p1), "change": r2(delta)})
                    elif p1 <= 0:
                        back = [c for c in later.columns if later.at[party, c] > 0]
                        churn.append({"customer": party, "previous": r2(p0), "change": r2(delta),
                                      "resumed": back[0] if back else None})
                    else:
                        contract.append({"customer": party, "previous": r2(p0), "current": r2(p1),
                                         "change": r2(delta)})
                change = float(cur[k] - prev[k])
                churn_t = sum(c["change"] for c in churn)
                contract_t = sum(c["change"] for c in contract)
                chan_t = sum(c["change"] for c in chan)
                growth = float(d[d > 0].sum())
                total_prev = float(m_rev.get(pd.Period(m0, freq="M"), 0.0))
                share = safe_div(-change, total_prev)
                parts = []
                if churn:
                    names = ", ".join(c["customer"] + (f" (resumed {month_label(c['resumed'])})" if c["resumed"]
                                                       else "") for c in churn[:5])
                    parts.append(f"{len(churn)} customer(s) churned ({fmt_money_short(churn_t, sym)}): {names}"
                                 + (f" and {len(churn) - 5} more" if len(churn) > 5 else ""))
                if chan:
                    parts.append("channel(s) fell: " + ", ".join(
                        f"{c['channel']} {fmt_money_short(c['previous'], sym)} -> {fmt_money_short(c['current'], sym)}"
                        for c in chan))
                if contract:
                    parts.append(f"{len(contract)} customer(s) paid less ({fmt_money_short(contract_t, sym)})")
                if growth > 0:
                    parts.append(f"partly offset by {fmt_money_short(growth, sym)} of growth elsewhere")
                expected = float(usual[k + 1]) if usual[k + 1] > 0 else float(prev[k])
                back = next((fm[j] for j in range(k + 2, len(fm)) if x[j] >= (1 - fall_share) * expected), None)
                dip = self._dip(weekly.get(stream) if weekly and not channel else None, m1, fall_share)
                if dip:
                    parts.insert(0, f"low from {dip['from']} to {dip['to']}"
                                    + (f", weekly orders down from about {dip['orders_before']} to {dip['orders_lowest']}"
                                       if dip.get("orders_before") else ""))
                out.append({
                    "stream": stream, "channel": channel, "name": label,
                    "found_by": [n for n, hit in (("sudden fall", sudden[k]), ("below usual", below[k + 1])) if hit],
                    "expected": r2(expected), "shortfall": r2(max(expected - float(cur[k]), 0.0)),
                    "recovered": back, "dip": dip, "month": m1, "previous_month": m0, "basis": basis,
                    "previous": r2(prev[k]), "current": r2(cur[k]), "change": r2(change),
                    "change_pct": r2(pct[k], 4), "robust_z": r2(z[k]), "typical_change_pct": r2(typical, 4),
                    "same_month_last_year": same_month,
                    "share_of_total_revenue": r2(share, 4),
                    "severity": "high" if share is not None and share >= REVENUE_DROP_HIGH_SHARE else "medium",
                    "churned": churn, "churned_total": r2(churn_t),
                    "contracted": contract[:10], "contracted_count": len(contract), "contracted_total": r2(contract_t),
                    "channels": chan, "channels_total": r2(chan_t), "growth_offset": r2(growth),
                    "explanation": "; ".join(parts) or "no single payer explains it",
                })
        out.sort(key=lambda a: (SEVERITY_ORDER[a["severity"]], a["change"]))
        return out, seasonal

    @staticmethod
    def _dip(weeks: list[dict] | None, month: str, share: float) -> dict | None:
        """First and last day of the longest run of weeks below (1 - share) x the 8 weeks before the month."""
        if not weeks:
            return None
        m = pd.Period(month, freq="M")
        w = pd.DataFrame(weeks)
        w["start"], w["end"] = pd.to_datetime(w["start"]), pd.to_datetime(w["end"])
        before = w[w["end"] < m.start_time].tail(8)
        near = w[(w["end"] >= m.start_time) & (w["start"] <= m.end_time)]
        if len(before) < 4 or near.empty:
            return None
        usual, runs, run = float(before["amount"].median()), [], []
        for r in near.itertuples():
            if r.amount < (1 - share) * usual:
                run.append(r)
            else:
                runs, run = runs + [run], []
        best = max(runs + [run], key=len)
        if not best:
            return None
        orders = {"orders_before": int(before["orders"].median()), "orders_lowest": int(min(r.orders for r in best))} \
            if "orders" in w and before["orders"].notna().all() else {}
        return {"from": str(best[0].start.date()), "to": str(best[-1].end.date()), "weeks": len(best),
                "usual_week": r2(usual), "lowest_week": r2(min(float(r.amount) for r in best)), **orders}

    def _insights(self, d: dict, ctx: PipelineContext) -> list[dict]:
        s = ctx.sym
        t, tr = d["totals"], d["trends"]
        ins = []
        profit_word = "profit" if t["operating_profit"] >= 0 else "loss"
        cash_view = (f" On a cash basis{t['cash_tax']}: operating {'profit' if t['cash']['operating_profit'] >= 0 else 'loss'} of "
                     f"{fmt_money(abs(t['cash']['operating_profit']), s)} "
                     f"({fmt_pct(t['cash']['operating_margin'])})." if t["basis"] == "accrual" else "")
        ins.append({"finding": f"Operating {profit_word} of {fmt_money(abs(t['operating_profit']), s)} on revenue of "
                               f"{fmt_money(t['revenue'], s)} (operating margin {fmt_pct(t['operating_margin'])}; "
                               f"{t['basis_label']}).{cash_view}",
                    "how": "Operating revenue - operating expenses; margin = operating profit / operating revenue. "
                           "Other income (interest, refunds, write-backs), investing (capex, deposits), financing "
                           "and transfers are excluded."})
        cg = (d.get("pnl") or {}).get("cost_of_goods")
        if cg:
            ins.append({"finding": f"Gross profit is {fmt_money(cg['gross_profit'], s)} "
                                   f"({fmt_pct(cg['gross_margin'])} of revenue); stock at cost is "
                                   f"{fmt_money(cg['closing_stock'], s)}, about {cg['stock_days']} days of sales.",
                        "how": "Cost of goods sold = opening stock + supplier bills before tax - closing stock."})
        for x in d["cross_checks"]:
            ins.append({"finding": f"[{x['severity'].upper()}] {x['title']}: {x['detail']}",
                        "how": "Compared " + ", ".join(x["files"]) + "."})
        rc = d.get("receivables")
        if rc:
            ins.append({"finding": f"{fmt_money(rc['overdue_total'], s)}{rc['tax']} of invoices are overdue "
                                   f"({fmt_pct(rc['overdue_share_of_monthly_revenue'])} of {rc['monthly_revenue_label']}); customers "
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
        ly = rv.get("same_period_last_year")
        if ly:
            ins.append({"finding": f"Against the same 3 months last year, revenue is {fmt_pct(ly['change'], 1, True)}"
                                   + (f" and operating costs {fmt_pct(le['change'], 1, True)}"
                                      if (le := tr["expenses"].get("same_period_last_year")) else "")
                                   + ". This comparison leaves out the season.",
                        "how": "Average of the last 3 full months / the same 3 months a year earlier."})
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
            movers = [c for c in d["expense_categories"] if c["recent_change"] is not None and not c["seasonal"]
                      and c["recent_change"] > 0.25 and (c["recent_3m_avg"] or 0) > 0.02 * (t["avg_monthly_expenses"] or 0)]
            for c in movers[:3]:
                ins.append({"finding": f"{c['category']} spend rose {fmt_pct(c['recent_change'], 0, True)}: "
                                       f"{fmt_money(c['recent_3m_avg'], s)}/month in the last 3 months vs "
                                       f"{fmt_money(c['prior_3m_avg'], s)} before"
                                       + (f", and {fmt_pct(ly['change'], 0, True)} on the same months last year"
                                          if (ly := c["same_period_last_year"]) else "") + ".",
                            "how": "Average of the last 3 full months vs the 3 months before them"
                                   + (" and the same 3 months last year." if ly else "; the history is too short to "
                                      "compare with last year.")})
            usual = [c for c in d["expense_categories"] if c["seasonal"] and c["recent_change"] > 0.25
                     and (c["recent_3m_avg"] or 0) > 0.02 * (t["avg_monthly_expenses"] or 0)]
            if usual:
                ins.append({"finding": "Seasonal cost rises, as in the same months last year: "
                                       + "; ".join(f"{c['category']} {fmt_pct(c['recent_change'], 0, True)} (last year "
                                                   f"{fmt_pct(c['same_period_last_year']['change_last_year'], 0, True)})"
                                                   for c in usual[:5]) + ".",
                            "how": "Last 3 full months vs the 3 before, this year and last year."})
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
            cl = d.get("anomalies_cleared") or []
            ins.append({"finding": f"{len(d['anomalies'])} unusual transaction(s) flagged for review, {hi} of "
                                   "them high severity (two or more independent warning signs, one extreme size "
                                   "outlier, or an unrefunded duplicate)."
                                   + (f" {len(cl)} large planned or periodic payment(s) were within their own "
                                      "history and are not flagged." if cl else ""),
                        "how": "Candidates: size outliers against the payee's own payments (customers only against "
                               "their own history), duplicates (checked against later refunds) and large "
                               "unclassified items. Severity counts independent signals: size outlier, new payee, "
                               "round amount, weekend or holiday, vague description."})
        for x in (d.get("revenue_drops") or [])[:3]:
            ins.append({"finding": f"{x['name']} fell {fmt_pct(x['change_pct'], 1, True)} in "
                                   f"{month_label(x['month'])} ({fmt_money(x['change'], s)}; a typical month moves "
                                   f"{fmt_pct(x['typical_change_pct'], 1, True)}): {x['explanation']}.",
                        "how": "Every stream and channel is tested against its own month-on-month changes and against "
                               "its previous 3 months relative to the rest of the business; the change is split by payer into churned customers, smaller payments, channels "
                               "and growth elsewhere."})
        cl = d.get("customer_losses")
        if cl and cl.get("churn_months_flagged"):
            cm = cl["churn_months_flagged"]
            ins.append({"finding": f"{len(cm)} month(s) with unusually high total churn: "
                                   + "; ".join(f"{month_label(m['month'])} {fmt_money(m['churned_total'], s)} "
                                               f"({fmt_pct(m['churn_share'], 1)} of recurring revenue, "
                                               f"{len(m['customers'])} customer(s)"
                                               + ("" if m["single_loss_flagged"] else ", none above the "
                                                  "per-customer threshold") + ")" for m in cm) + ".",
                        "how": cl["churn_month_rule"] + "."})
        if cl and cl["flagged"]:
            top = cl["flagged"][:3]
            ins.append({"finding": f"{len(cl['flagged'])} single-customer revenue loss(es) above "
                                   f"{cl['threshold_share']:.0%} of recurring revenue, {cl['flagged_while_revenue_rose']} "
                                   "of them in months when total revenue still rose: "
                                   + "; ".join(f"{r['customer']} {month_label(r['month'])} {r['kind']} "
                                               f"(-{fmt_money(r['lost'], s)}, {fmt_pct(r['share_of_recurring'], 1)})"
                                               for r in top) + (" and more" if len(cl["flagged"]) > 3 else "") + ".",
                        "how": cl["rule"] + "."})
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
            self.check_close(f"expense categories reconcile to {'reported' if d.get('pnl') else 'cash'} expenses",
                             sum(c["total"] for c in d["expense_categories"]),
                             t["expenses"] if d.get("pnl") else t["cash"]["expenses"], tol=1.0),
            *([self.check_close("revenue streams reconcile to reported revenue",
                                sum(x["total"] for x in d["revenue_streams"]), t["revenue"], tol=1.0),
               self.check_close("cost of goods sold = opening stock + purchases - closing stock",
                                (cg := d["pnl"]["cost_of_goods"])["opening_stock"] + cg["purchases"]
                                - cg["closing_stock"], cg["cost_of_goods_sold"], tol=1.0)]
              if d.get("pnl") and d["pnl"]["cost_of_goods"] else []),
            self.check_close("operating profit = operating revenue - operating expenses", t["revenue"] - t["expenses"], t["operating_profit"],
                             tol=0.05),
            self.check_true("monthly table covers every month", len(d["monthly"]) == len(ctx.months),
                            f"{len(d['monthly'])} rows for {len(ctx.months)} months"),
            *([self.check_close("accrual revenue - increase in receivables = cash revenue",
                                (rc := d["receivables"]["accrual_vs_cash"])["accrual_total"]
                                - rc["change_in_outstanding"], t["cash"]["revenue"], tol=1.0)]
              if d["receivables"] else []),
            self.check_close("revenue drops: churn + smaller payments + channels + growth = change",
                             sum(x["churned_total"] + x["contracted_total"] + x["channels_total"] + x["growth_offset"]
                                 for x in d["revenue_drops"]),
                             sum(x["change"] for x in d["revenue_drops"]), tol=1.0),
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
             f"{rc['as_of']}: **{fmt_money(rc['outstanding_total'], s)} outstanding{rc['tax']}, of which "
             f"{fmt_money(rc['overdue_total'], s)} is overdue** "
             f"({fmt_pct(rc['overdue_share_of_monthly_revenue'])} of average {rc['monthly_revenue_label']} of "
             f"{fmt_money(rc['monthly_revenue_reference'], s)}).", ""]
        if rc.get("triggers"):
            fired = [t for t in rc["triggers"] if t["fired"]]
            L += [(f"**Receivables risk ({rc['risk']['severity'].upper()}):** {len(fired)} of "
                   f"{len(rc['triggers'])} triggers fired." if rc["risk"] else
                   "**Receivables risk:** no trigger fired."), "",
                  md_table(["Trigger", "Fired", "Detail"],
                           [(t["trigger"], "YES" if t["fired"] else "no", t["detail"]) for t in rc["triggers"]],
                           "lll"), ""]
        elif rc["risk"]:
            L += [f"**Receivables risk ({rc['risk']['severity'].upper()}):** overdue invoices exceed "
                  f"{fmt_pct(rc['overdue_risk_threshold'], 0)} of monthly operating revenue.", ""]
        L += ["**Ageing** (days past the due date)", "",
              md_table(["Bucket", "Invoices", f"Amount{rc['tax']}"],
                       [(a["bucket"] + ("" if a["bucket"] == "Not yet due" else " days"), a["documents"],
                         fmt_money(a["amount"], s)) for a in rc["ageing"]]
                       + [("**Total outstanding**", sum(a["documents"] for a in rc["ageing"]),
                           f"**{fmt_money(rc['outstanding_total'], s)}**")], "lrr"), "",
              "**Top overdue customers**", "",
              md_table(["Customer", f"Overdue{rc['tax']}", "Invoices", "Oldest (days past due)", "Last payment"],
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
                  md_table(["Customer", f"Overdue{rc['tax']}", "Last payment", "Days since"],
                           [(r["party"], fmt_money(r["overdue"], s), r["last_payment"] or "never",
                             r["days_since_last_payment"] if r["days_since_last_payment"] is not None else "-")
                            for r in rc["stopped_paying"]], "lrlr"), ""]
        pb = rc.get("payment_behaviour")
        if pb and pb["chronic_late_payers"]:
            both = pb.get("also_stopped_paying") or []
            L += [f"**Chronic late payers** ({pb['chronic_late_rule']}); "
                  f"{fmt_money(pb['chronic_cash_tied_up'], s)} of cash would arrive earlier if they paid on time "
                  f"({pb['cash_tied_up_rule']})"
                  + (f". {', '.join(both)} also stopped paying: listed on both lists, money counted once, under "
                     "stopped paying" if both else "") + ":", "",
                  md_table(["Customer", "Paid invoices", "Median days late", "Median days to pay", "Paid late",
                            f"Cash tied up{rc['tax']}"],
                           [(r["party"], r["documents_paid"], r["median_days_late"], r["median_days_to_pay"],
                             fmt_pct(r["share_paid_late"], 0),
                             "counted under stopped paying" if r["stopped_paying"]
                             else fmt_money(r["cash_tied_up"], s) if r["active"] else "no longer invoiced")
                            for r in pb["chronic_late_payers"]], "lrrrrr"), ""]
        L += ["**Accrual vs cash revenue**", "",
              md_table(["", f"Amount{rc['tax']}"], [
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

    @staticmethod
    def render_cross_checks(items: list[dict], s: str, heading: str = "## Findings from comparing the files") -> list[str]:
        if not items:
            return []
        return [heading, "",
                md_table(["Severity", "Finding", "Amount", "Detail", "What to do", "Files compared"],
                         [(x["severity"].upper(), x["title"], fmt_money(x["amount"], s), x["detail"], x["action"],
                           ", ".join(x["files"])) for x in items], "llrlll"), ""]

    @staticmethod
    def render_payables(pb: dict | None, s: str, heading: str = "## Payables") -> list[str]:
        """Unpaid supplier bills; shared with the CFO report."""
        if not pb:
            return []
        co = pb["collection"]
        return [heading, "",
                f"From `{pb['file']}` ({pb['documents']} bills, linked to the cash ledger by bill number). Position at "
                f"{pb['as_of']}: **{fmt_money(pb['outstanding_total'], s)} owed to suppliers{pb.get('tax', '')}, of which "
                f"{fmt_money(pb['overdue_total'], s)} is overdue**. Bills were paid "
                f"{co['average_days_to_collect']} days after issue on average (last 6 months "
                f"{co['average_days_to_collect_last_6m']}).", "",
                md_table(["Supplier", f"Overdue{pb.get('tax', '')}", "Bills", "Oldest (days past due)"],
                         [(r["party"], fmt_money(r["overdue"], s), r["documents_overdue"], r["oldest_days_past_due"])
                          for r in pb["top_overdue"]] or [("(none)", "", "", "")], "lrrr"), ""]

    @staticmethod
    def render_working_capital(rows: list[dict], s: str, heading: str = "## Working capital") -> list[str]:
        """Receivable, stock and payable days against their usual level for the time of year; shared with the CFO report."""
        if not rows:
            return []
        return [heading, "",
                md_table(["Item", month_label(rows[0]["month"]), "Usual", "Normal range", "Result", "Money outside the usual level",
                          "Compared with"],
                         [(f"{x['metric'].capitalize()} days", f"{x['days']:.0f}", f"{x['usual_days']:.0f}",
                           f"{x['normal_range'][0]:.0f} to {x['normal_range'][1]:.0f}",
                           "normal" if x["state"] == "normal" else f"**{x['state']} normal**",
                           f"{fmt_money(x['amount_outside_usual'], s)}{x['tax']}" if x["state"] != "normal" else "-", x["compared_with"])
                          for x in rows], "lrrrlrl"), "",
                "Days = balance at the end of the month / the last 3 months of "
                + ", ".join(f"{x['of']} ({x['metric']})" for x in rows) + " x the days in them.", ""]

    @staticmethod
    def render_pnl(d: dict, s: str, heading: str = "## Profit and loss") -> list[str]:
        """Profit and loss rebuilt from all files: streams, cost of goods, other costs, interest and tax."""
        p = d.get("pnl")
        if not p:
            return []
        t, cg, below = d["totals"], p["cost_of_goods"], p["below_operating_profit"]
        tax = t["reporting_tax"].replace(" excl. ", "") or "sales tax"
        rows = [(f"Revenue: {x['category']}", fmt_money(x["total"], s), fmt_pct(x["share"])) for x in d["revenue_streams"]]
        rows.append(("**Revenue**", f"**{fmt_money(t['revenue'], s)}**", "100.0%"))
        first = [c for c in d["expense_categories"] if c["category"] == "Cost of goods sold"]
        rest = [c for c in d["expense_categories"] if c not in first]
        rows += [(c["category"], fmt_money(-c["total"], s), fmt_pct(c["share_of_revenue"])) for c in first]
        if cg:
            rows.append(("**Gross profit**", f"**{fmt_money(cg['gross_profit'], s)}**", fmt_pct(cg["gross_margin"])))
        rows += [(c["category"], fmt_money(-c["total"], s), fmt_pct(c["share_of_revenue"])) for c in rest]
        rows.append(("**Operating profit**", f"**{fmt_money(t['operating_profit'], s)}**", fmt_pct(t["operating_margin"])))
        for k, name in (("bank_interest_paid", "Bank interest"), ("loan_interest", "Loan interest (from the schedule)"),
                        ("income_tax_paid", "Income tax paid")):
            if below[k]:
                rows.append((name, fmt_money(-below[k], s), fmt_pct(safe_div(below[k], t["revenue"]))))
        rows.append(("**Profit after interest and tax**", f"**{fmt_money(below['profit_after_interest_and_tax'], s)}**",
                     fmt_pct(safe_div(below["profit_after_interest_and_tax"], t["revenue"]))))
        L = [heading, "", f"Built from {', '.join(p['files'])} and the cash ledger; {p['basis_label']}. {first_upper(tax)} paid "
             f"over ({fmt_money(p['sales_tax_paid_excluded'], s)}) is not a cost. Result is {below['note']}.", "",
             md_table(["Line", f"Amount{t['reporting_tax']}", "% of revenue"], rows, "lrr"), ""]
        L += [f"*Note: {n}*" for n in p["notes"]] + ([""] if p["notes"] else [])
        u = p["unlabelled"]
        if u["suggestions"]:
            L += [f"**Still to label:** {len(u['suggestions'])} row(s) have a likely label with too little evidence to "
                  "apply: " + "; ".join(f"{x['date']} {x['description']} ({fmt_money(x['amount'], s)}) - "
                                        f"{x['suggested_category']}, {x['same_label_rows']} matching row(s)"
                                        for x in u["suggestions"][:5])
                  + f". Accepting them changes operating profit by {fmt_money(u['operating_profit_effect'], s)}.", ""]
        return L

    def _render_receivables(self, rc, s):
        return self.render_receivables(rc, s)

    @staticmethod
    def render_unusual(anomalies: list[dict], s: str, n: int = 10, tax: str = "") -> list[str]:
        """Top-n unusual transactions table; shared with the CFO report."""
        return [md_table(["#", "Date", "Description", f"Amount{tax}", "Severity", "Signals", "Reason"],
                         [(i, a["date"], a["description"][:48], fmt_money(a["amount"], s), a["severity"].upper(),
                           f"{a.get('signal_count', 0)}/{len(SIGNALS)}"
                           + (": " + ", ".join(a["signals"]) if a.get("signals") else "")
                           + (" (duplicate rule)" if a.get("duplicate") else ""),
                           a["reason"]) for i, a in enumerate(anomalies[:n], 1)], "rllrlll")]

    @staticmethod
    def render_revenue_drops(drops: list[dict], s: str, heading: str = "## Revenue anomalies",
                             seasonal: list[dict] | None = None) -> list[str]:
        """Month-on-month drops per revenue stream with the customers / channels behind them; shared with the
        CFO report."""
        tail = (["Not flagged: "
                 + "; ".join(f"{x['stream']} {month_label(x['month'])} {fmt_pct(x['change_pct'], 1, True)} "
                             f"({x['why']})" for x in seasonal), ""] if seasonal else [])
        if not drops:
            return [heading, "", "No revenue stream or channel had an unusual drop.", "", *tail]
        L = [heading, "", f"Basis: {drops[0]['basis']}.", "",
             md_table(["Stream / channel", "Month", "Change", "Below usual by", "Recovered", "Typical month",
                       "Same month last year", "Robust z", "Found by", "Severity", "What moved"],
                      [(x["name"], month_label(x["month"]),
                        f"{fmt_money(x['change'], s)} ({fmt_pct(x['change_pct'], 1, True)})",
                        fmt_money(x["shortfall"], s), month_label(x["recovered"]) if x["recovered"] else "not yet",
                        fmt_pct(x["typical_change_pct"], 1, True),
                        (f"{fmt_pct(x['same_month_last_year']['change_pct'], 1, True)} "
                         f"({month_label(x['same_month_last_year']['month'])})")
                        if x.get("same_month_last_year") else "no data",
                        x["robust_z"], ", ".join(x["found_by"]), x["severity"].upper(), x["explanation"]) for x in drops],
                      "llrrlrrrlll"), ""]
        return L + tail

    @staticmethod
    def render_cost_changes(cc: list[dict], s: str, heading: str = "**Recurring costs changed**") -> list[str]:
        """Size outliers whose new amount repeated in the following payments: reported once, not as anomalies."""
        if not cc:
            return []
        return [f"{heading} - {len(cc)} payment(s) far above their earlier level whose new amount repeated in the "
                f"next {REPEAT_PERIODS} payments (within {REPEAT_TOLERANCE:.0%}); a new price or level, reported once "
                "and not counted as unusual transactions:", "",
                md_table(["From", "Description", "Previous level", "New amount", "Change", "Repeated by"],
                         [(c["date"], c["description"][:44], fmt_money(c["previous_level"], s),
                           fmt_money(c["new_amount"], s),
                           f"{fmt_money(c['change'], s)} ({fmt_pct(c['change_pct'], 0, True)})",
                           ", ".join(fmt_money(f, s) for f in c["repeated_by"])) for c in cc], "llrrrl"), ""]

    @staticmethod
    def render_customer_losses(cl: dict | None, s: str, heading: str = "## Revenue lost from customers") -> list[str]:
        """Revenue lost from recurring customers every month, and the single losses that were flagged."""
        if not cl:
            return []
        L = [heading, "", f"Basis: {cl['basis']}. Rule: {cl['rule']}.", "",
             md_table(["Month", "Recurring revenue (prev. month)", "Total revenue change", "Customers losing revenue",
                       "Churned", "Lost to churn", "Revenue lost", "Churn robust z", "Flagged"],
                      [(month_label(m["month"]), fmt_money(m["recurring_revenue_previous"], s),
                        fmt_money(m["total_revenue_change"], s), m["customers_lost_revenue"], m["churned"],
                        f"{fmt_money(m['churned_total'], s)} ({fmt_pct(m['churn_share'], 1)})",
                        fmt_money(m["lost_total"], s), m["churn_z"],
                        ", ".join(x for x in ([f"{m['flagged']} customer(s)"] if m["flagged"] else [])
                                  + (["churn month"] if m["churn_month_outlier"] else [])) or "-")
                       for m in cl["by_month"]], "lrrrrrrrl"), ""]
        if cl.get("churn_months_flagged"):
            L += [f"**Months with unusual total churn** ({cl['churn_month_rule']}):", "",
                  md_table(["Month", "Lost to churn", "Share of recurring", "Robust z", "Customers",
                            "A single loss also flagged"],
                           [(month_label(m["month"]), fmt_money(m["churned_total"], s), fmt_pct(m["churn_share"], 1),
                             m["robust_z"], ", ".join(m["customers"]), "yes" if m["single_loss_flagged"] else "no")
                            for m in cl["churn_months_flagged"]], "lrrrll"), ""]
        if cl["flagged"]:
            L += [f"**Flagged losses** (one customer above {cl['threshold_share']:.0%} of recurring revenue; "
                  f"{cl['flagged_while_revenue_rose']} of {len(cl['flagged'])} in months when total revenue rose):", "",
                  md_table(["Month", "Customer", "Kind", "Previous month", "This month", "Lost", "Share of recurring",
                            "Total revenue change"],
                           [(month_label(r["month"]), r["customer"], r["kind"], fmt_money(r["previous"], s),
                             fmt_money(r["current"], s), fmt_money(r["lost"], s),
                             fmt_pct(r["share_of_recurring"], 1), fmt_money(r["total_revenue_change"], s))
                            for r in cl["flagged"]], "lllrrrrr"), ""]
        else:
            L += [f"No single customer's loss was above {cl['threshold_share']:.0%} of recurring revenue.", ""]
        return L

    def render(self, d: dict, ctx: PipelineContext) -> str:
        s = ctx.sym
        t, p = d["totals"], d["period"]
        L = [f"# Financial Summary - {ctx.config.company_name}", "",
             f"*Agent 1: {self.name} | Period {p['start']} to {p['end']} ({p['months']} months, "
             f"{p['full_months']} full) | All figures computed in Python from validated transactions.*", "",
             "## Headline figures", "",
             f"Reporting basis for profit, margin and growth: **{t['basis_label']}**. Cash flow, burn and runway "
             "are always on a cash basis.", "",
             md_table(["Metric", f"Reporting basis{ctx.rep}", f"Cash basis{ctx.incl}", "How it is calculated"], [
                 ("Operating revenue", fmt_money(t["revenue"], s), fmt_money(t["cash"]["revenue"], s),
                  f"Invoices, orders and settlements{ctx.rep} / operating_revenue receipts{ctx.incl} (cash)"
                  if d.get("pnl") else
                  "Invoices on their issue date (accrual) / operating_revenue receipts (cash)"
                  if t["basis"] == "accrual" else "Sum of operating_revenue entries"),
                 ("Operating expenses", fmt_money(t["expenses"], s), fmt_money(t["cash"]["expenses"], s),
                  f"Cost of goods sold + other operating costs{ctx.rep} / all operating payments{ctx.incl} (cash)"
                  if d.get("pnl") else "Sum of operating_expense entries"),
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
             *self.render_pnl(d, s), *self.render_cross_checks(d["cross_checks"], s),
             *self._render_receivables(d["receivables"], s), *self.render_payables(d["payables"], s),
             *self.render_working_capital(d["working_capital"], s),
             "## Key insights", ""]
        for i in d["insights"]:
            L.append(f"- **{i['finding']}**  \n  *How:* {i['how']}")
        L += ["", "## Monthly trend", "",
              md_table(["Month", f"Operating revenue{ctx.rep}", f"Operating expenses{ctx.rep}", "Operating profit", "Margin",
                        "Rev. growth", f"Revenue (cash{ctx.incl})", f"Op. profit (cash{ctx.incl})", "Other income"],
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
              md_table(["Category", f"Total{ctx.rep}", "% of expenses", "% of revenue", "Avg / month", "Last 3m vs prior",
                        "Same months last year", "Txns"],
                       [(c["category"], fmt_money(c["total"], s), fmt_pct(c["share_of_expenses"]),
                         fmt_pct(c["share_of_revenue"]), fmt_money(c["avg_monthly"], s),
                         fmt_pct(c["recent_change"], 0, True),
                         fmt_pct((c["same_period_last_year"] or {}).get("change"), 0, True), c["transactions"])
                        for c in d["expense_categories"]]),
              "", "## Revenue", "",
              md_table(["Stream", f"Total{ctx.rep}", "Share"], [(r["category"], fmt_money(r["total"], s), fmt_pct(r["share"]))
                                                      for r in d["revenue_streams"]]), "",
              f"Top customers (grouped by {d['customers']['basis']}, {d['customers']['distinct_customers']} "
              f"customers; share of {d['customers']['share_denominator']}):", "",
              md_table(["Customer", f"Revenue{ctx.rep}", "Share"],
                       [(c["name"], fmt_money(c["total"], s), fmt_pct(c["share"]))
                        for c in d["customers"]["top"]]), "",
              *(["Sales channels (collect from many customers, so not counted as a customer in the concentration "
                 "test):", "",
                 md_table(["Channel", f"Revenue{ctx.rep}", "Share", "Why it is a channel"],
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
              ]), "", *self.render_revenue_drops(d.get("revenue_drops") or [], s,
                                                     seasonal=d.get("revenue_drops_seasonal")),
              *self.render_customer_losses(d.get("customer_losses"), s),
              "## Unusual transactions", ""]
        if d["anomalies"]:
            n = d["anomalies"]
            L += [f"{len(n)} flagged: {sum(a['severity'] == 'high' for a in n)} high, "
                  f"{sum(a['severity'] == 'medium' for a in n)} medium, {sum(a['severity'] == 'low' for a in n)} low. "
                  "Top 10 by severity, then amount:", "",
                  *self.render_unusual(n, s, tax=ctx.incl), ""]
            if len(n) > 10:
                L.append(f"*{len(n) - 10} more in output/data/financial_summary.json.*")
        else:
            L.append("No unusual transactions detected.")
        cl = d.get("anomalies_cleared") or []
        if cl:
            L += ["", f"**Checked and not flagged** - {len(cl)} large planned or periodic payment(s) compared with "
                  "the same sub-category (or payee) in earlier periods:", "",
                  md_table(["Date", "Description", "Amount", "Why it is expected"],
                           [(c["date"], c["description"][:48], fmt_money(c["amount"], s), c["why"])
                            for c in cl[:10]], "llrl")]
        L += ["", *self.render_cost_changes(d.get("recurring_cost_changes") or [], s)]
        cfg = ctx.config
        cal = cfg.calendar().summary()
        L += ["", "## Method notes", "",
              f"- Profit, margin and growth: {d['totals']['basis_label']}. Cash flow, burn and runway are always "
              "cash basis. Deferred revenue and depreciation are not modelled.",
              "- Severity of unusual transactions = the number of independent warning signs: size outlier, new "
              f"payee (first seen after the first {NEW_PAYEE_GRACE_DAYS} days), round amount (a multiple of "
              f"{fmt_money(cfg.round_amount_min, s)} or more; the same rule for every payee), a date on a day off (weekend: "
              f"{', '.join(cal['weekend_days'])}, {cal['weekend_source']}; holidays: {cal['holidays']}, "
              f"{cal['holiday_source']}), vague "
              "description (placeholder words such as misc / sundry, or no informative words and no reference). Two "
              f"or more = HIGH, one = MEDIUM, none = LOW; one extreme size outlier (robust z above "
              f"{cfg.extreme_z_threshold:g}) is HIGH on its own; round amounts do not count in categories where they "
              f"are normal ({', '.join(cfg.round_normal_categories or []) or 'none'}); "
              "items under "
              f"{IMMATERIAL_SHARE:.0%} of average monthly expenses are one level lower. Duplicates: HIGH unless a "
              "later refund is found (then LOW). Large unclassified items are at least MEDIUM.",
              "- Planned and periodic spend (sub-category matching "
              f"{', '.join(cfg.planned_subcategories or []) or 'none'}, or a sub-category / payee active in at most "
              "about two months a year) is compared with the same sub-category (or payee) in earlier periods: "
              f"expected up to {fmt_pct(cfg.planned_growth_tolerance, 0, True)} above the largest earlier payment; "
              "a planned item with no earlier payment is expected.",
              "- Sales channels: a payer pooling on average "
              f"{CHANNEL_MIN_REFS}+ distinct order references a month (or listed in revenue_channels) is a channel, "
              "not a customer.",
              f"- Unusual-size test: robust z = (x - median) / spread, spread = the larger of 1.4826 x MAD and "
              f"{MIN_SPREAD_SHARE:.0%} of the median, against the same payee's "
              f"last {PAYEE_HISTORY_WINDOW} EARLIER payments (same category and sub-category; later payments are "
              f"never used), flagged above {cfg.anomaly_z_threshold} and {MIN_DEVIATION:.0%}+ above their median; "
              f"a payment within {MIN_DEVIATION:.0%} of the one just before it continues that level; at least "
              f"{PAYEE_HISTORY_MIN} earlier payments are needed. A payee's first payment is compared with the "
              "earlier payments in its category instead. With 12+ months of history, a payment or receipt within "
              f"{fmt_pct(SAME_MONTH_TOLERANCE, 0, True)} of the same party's amount in the same month last year, or one "
              "month either side of it (scaled by any recurring cost change recorded since), is expected and not flagged. Incoming money is only compared with the same customer's own payments; sales channels are "
              "not tested.",
              f"- Revenue anomalies, for every stream and channel: robust z-score of the month-on-month % change "
              f"against its other months, at or below -{cfg.revenue_drop_z_threshold}; or {cfg.stream_drop_share:.0%}+ "
              "below the median of the previous 3 months while the rest of the business was not. Customer churn is "
              "a separate test. HIGH when the drop is "
              f"{REVENUE_DROP_HIGH_SHARE:.0%}+ of the previous month's total operating revenue. Churned = revenue "
              "in the previous month and none in the drop month.",
              f"- One-off test: a single payment above {ctx.config.large_txn_share:.0%} of its month's expenses in "
              "a category active in fewer than half the months.",
              "- Partial months are included in totals but excluded from trend statistics and averages.", ""]
        return "\n".join(L)
