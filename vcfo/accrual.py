"""Accrual profit and loss, net of sales tax (GST, VAT), built from every file that records the business.

Revenue   invoices at their pre-tax value on the issue date (less credit notes), orders that were not cancelled or
          returned on the order date, marketplace sales less returns at the end of each settlement week, plus any
          ledger revenue that none of these files covers, when paid.
Costs     cost of goods sold = opening stock + bills (pre-tax) - closing stock where stock counts exist, otherwise
          bills on their issue date; marketplace fees from the settlements; gateway charges = online money collected
          less what reached the bank; all other operating payments from the ledger when paid.
Left out  sales tax collected and paid over (it is not income or cost) and income tax (below operating profit).

The cash view is unchanged. Built only when there is an invoice file and at least one of: a pre-tax column, orders,
settlements or stock counts; otherwise the simpler document-based accrual of vcfo/documents.py is used."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .classification import FINANCING, OPERATING_REVENUE, OPEX, OTHER_INCOME
from .documents import PAYABLE, RECEIVABLE
from .subledgers import LOAN, ORDERS, SETTLEMENTS, STOCK, label_suggestions
from .utils import fmt_money, payer_name

SALES_TAX_RX = re.compile(r"\b(?:gst|vat|sales tax|service tax)\b", re.I)
INCOME_TAX_RX = re.compile(r"\b(?:income tax|corporate tax|advance tax|corporation tax)\b", re.I)
GATEWAY_DAYS = 2                 # usual days from order to bank
GATEWAY_MAX_SHARE = 0.10         # an implied gateway charge above this share of collections is not a charge
RECEIPTS_MIN_SHARE = 0.75        # a ledger category must hold at least this share of the online collections
MANY = "(many customers)"


def _title(file: str) -> str:
    return re.sub(r"[_\-]+", " ", re.sub(r"\.\w+(\[.*\])?$", "", file.split(",")[0])).strip().capitalize()


def sales_tax_labels(tx: pd.DataFrame, pnl: dict[str, Any] | None, cfg) -> dict[str, str]:
    """What the sales tax is called, and the label for figures on each basis. Ledger, invoice and bill amounts include the
    tax when a rate is known and the ledger shows the tax being paid over (or the profit and loss had to take it out)."""
    name = getattr(cfg, "tax_name", "sales tax")
    rate = (pnl or {}).get("sales_tax_rate") or getattr(cfg, "sales_tax_rate", None)
    paid = ((tx["amount"] < 0) & (tx["flow"] == OPEX) & tx["category"].str.contains(SALES_TAX_RX)).any()
    cash = f" incl. {name}" if rate and (pnl or paid) else ""
    return {"name": name, "cash": cash, "reporting": f" excl. {name}" if pnl and rate else cash}


def settlement_base(file: str) -> str:
    """'marketplace_settlements.csv' -> 'Marketplace': what the settlement file calls the channel."""
    return re.sub(r"\s*\b(?:settlements?|payouts?|statements?|reports?)\b.*$", "", _title(file), flags=re.I) or _title(file)


def _largest(docs: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    return max((d for d in docs if d["kind"] == kind), key=lambda d: len(d["frame"]), default=None)


def build_pnl(docs: list[dict[str, Any]], subs: dict[str, dict[str, Any]], tx: pd.DataFrame,
              period: tuple[str, str], cfg) -> dict[str, Any] | None:
    recv, payb = _largest(docs, RECEIVABLE), _largest(docs, PAYABLE)
    if recv is None or not (recv["has_net"] or {ORDERS, SETTLEMENTS, STOCK} & set(subs)):
        return None
    start, end = pd.Timestamp(period[0]), pd.Timestamp(period[1])
    months = pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")
    notes: list[str] = []
    suggestions = label_suggestions(tx)

    def inside(dates: pd.Series) -> pd.Series:
        return (dates >= start) & (dates < end + pd.Timedelta(days=1))

    def by_month(dates: pd.Series, values: pd.Series) -> pd.Series:
        keep = inside(dates)
        return values[keep].groupby(dates[keep].dt.to_period("M")).sum().reindex(months, fill_value=0.0).astype(float)

    # ---- sales-tax rate for tax-inclusive files
    rate, rate_basis = cfg.sales_tax_rate, "company_profile.json"
    if rate is None and recv["has_net"] and recv["frame"]["net"].sum():
        rate = float(recv["frame"]["amount"].sum() / recv["frame"]["net"].sum()) - 1
        rate_basis = f"tax / pre-tax value in {recv['file']}"
    rate = float(rate or 0.0)

    streams: dict[str, pd.Series] = {}
    lines: list[pd.DataFrame] = []
    channels: dict[str, str] = {}
    weekly: dict[str, list] = {}
    costs: dict[str, dict[str, Any]] = {}

    def add_stream(name: str, dates: pd.Series, values: pd.Series, party: pd.Series | str) -> None:
        streams[name] = by_month(dates, values)
        keep = inside(dates)
        lines.append(pd.DataFrame({"month": dates[keep].dt.to_period("M").astype(str), "stream": name,
                                   "party": party[keep] if isinstance(party, pd.Series) else party,
                                   "amount": values[keep]}))

    def add_cost(name: str, std: str, s: pd.Series, n: int, basis: str) -> None:
        if float(s.abs().sum()) > 0:
            costs[name] = {"std_category": std, "series": s, "transactions": int(n), "basis": basis}

    f, cn = recv["frame"], recv["credits"]
    both = pd.concat([f.assign(v=f["net"]), cn.assign(v=-cn["net"])], ignore_index=True)
    add_stream(_title(recv["file"]), both["doc_date"], both["v"], both["party"].replace("", "Unknown"))

    # ---- which ledger revenue is already counted from a file
    linked = tx["linked_file"]
    revenue = tx["flow"] == OPERATING_REVENUE
    covered = tx["reference_id"].isin(set(f["doc_id"]))
    # receipts labelled like the invoice receipts but matched to no invoice: unallocated, not extra revenue
    inv_cats = set(tx.loc[covered & revenue & (tx["amount"] > 0), "category"])
    unallocated = revenue & ~covered & (linked == "") & tx["category"].isin(inv_cats)
    covered |= unallocated

    ledger_channels: list[str] = []
    if SETTLEMENTS in subs:
        s, info, file = (subs[SETTLEMENTS][k] for k in ("frame", "info", "file"))
        when = s["end"] if "end" in s else s["date"]
        if "start" in s:                             # a settlement week running past the period end
            when = when.where(~((when > end) & (s["start"] <= end)), end)
        div = 1 + rate if info["tax_inclusive"] else 1.0
        name = _title(file)
        add_stream(name, when, (s["gross"] - s["returns"]) / div, f"{name} {MANY}")
        channels[f"{name} {MANY}"] = "settlement file: one payout covers many orders"
        add_cost(f"{settlement_base(file)} fees", "Selling Fees", by_month(when, s["fees"]), int(inside(when).sum()),
                 f"{', '.join(info['fee_columns'])} in {file}, before tax")
        mine = linked == file
        covered |= mine | (revenue & tx["category"].isin(set(tx.loc[mine & revenue, "category"])))
        ledger_channels = sorted({payer_name(a, b) for a, b in zip(tx.loc[mine, "description"],
                                                                   tx.loc[mine, "counterparty"])})

        if "start" in s and "end" in s:
            weekly[name] = [{"start": str(a.date()), "end": str(b.date()), "amount": round(float(v), 2),
                             **({"orders": int(n)} if "orders" in s else {})}
                            for a, b, v, n in zip(s["start"], s["end"], s["gross"] - s["returns"],
                                                  s["orders"] if "orders" in s else [0] * len(s)) if inside(pd.Series([a]))[0]]

    gateway = None
    if ORDERS in subs:
        o, info, file = (subs[ORDERS][k] for k in ("frame", "info", "file"))
        div = 1 + rate if info["tax_inclusive"] else 1.0
        name = _title(file)
        add_stream(name, o["date"], (o["amount"] / div).where(o["sale"], 0.0), f"{name} {MANY}")
        channels[f"{name} {MANY}"] = "order file: many small orders"
        wk = o[o["sale"] & inside(o["date"])]
        wk = wk.groupby(wk["date"].dt.to_period("W"))["amount"].agg(["sum", "size"])
        weekly[name] = [{"start": str(p.start_time.date()), "end": str(p.end_time.date()), "amount": round(float(r["sum"]), 2),
                         "orders": int(r["size"])} for p, r in wk.iterrows()]
        # money collected online that should have reached the bank by the end of the period
        cutoff = end - pd.Timedelta(days=GATEWAY_DAYS)
        back_on = o["refund_date"].fillna(o["date"]) if "refund_date" in o else o["date"]
        took = float(o.loc[~o["cancelled"] & (o["date"] >= start) & (o["date"] <= cutoff), "amount"].sum())
        back = float(o.loc[~o["cancelled"] & ~o["sale"] & (o["date"] >= start) & (back_on <= cutoff), "amount"].sum())
        due = took - back
        totals = tx[revenue & ~covered].groupby("category")["amount"].sum()
        totals = totals[(totals >= RECEIPTS_MIN_SHARE * due) & (totals <= 1.02 * due)] if due > 0 else totals.iloc[:0]
        if len(totals):
            cat, got = str(totals.idxmax()), float(totals.max())
            covered |= revenue & (tx["category"] == cat)
            unlabelled = sum(h["amount"] for h in suggestions if h["suggested_category"] == cat)
            gap = due - got - unlabelled
            gateway = {"orders_file": file, "ledger_category": cat, "collected_net_of_refunds": round(due, 2),
                       "received": round(got, 2), "unlabelled_receipts": round(unlabelled, 2), "gap": round(gap, 2),
                       "gap_share": round(gap / due, 4)}
            if 0 < gap / due <= GATEWAY_MAX_SHARE:
                base = streams[name]
                add_cost("Payment gateway charges", "Bank & Payment Fees", base / base.sum() * gap,
                         int(o["sale"].sum()),
                         f"online money collected less refunds ({file}) minus '{cat}' receipts, spread over the "
                         "months by online sales")
            else:
                notes.append(f"Online collections and '{cat}' receipts differ by {gap / due:.1%}, too much (or too "
                             "little) to be a gateway charge; not counted as a cost.")
        else:
            notes.append(f"No ledger revenue category matches the money collected in {file}.")

    for cat, g in tx[revenue & ~covered].groupby("category"):
        who = pd.Series([payer_name(a, b) for a, b in zip(g["description"], g["counterparty"])], index=g.index)
        add_stream(f"{cat} (when paid)", g["date"], g["amount"], who)
    m_rev = sum(streams.values())

    # ---- cost of goods sold
    cogs_info, bill_ids = None, set()
    if payb is not None:
        b, bc = payb["frame"], payb["credits"]
        bill_ids = set(b["doc_id"])
        purchases = by_month(b["doc_date"], b["net"]) - by_month(bc["doc_date"], bc["net"])
        stock = _stock(subs, months, start, cfg)
        if stock is not None:
            opening, close = stock
            cogs = close.shift(1, fill_value=opening) + purchases - close
            add_cost("Cost of goods sold", "Cost of Revenue", cogs, len(b),
                     f"opening stock + bills before tax ({payb['file']}) - closing stock ({subs[STOCK]['file']})")
            gross, last3 = m_rev - cogs, float(cogs.iloc[-3:].mean())
            cogs_info = {"opening_stock": round(opening, 2), "closing_stock": round(float(close.iloc[-1]), 2),
                         "purchases": round(float(purchases.sum()), 2), "cost_of_goods_sold": round(float(cogs.sum()), 2),
                         "gross_profit": round(float(gross.sum()), 2),
                         "gross_margin": round(float(gross.sum() / m_rev.sum()), 4) if m_rev.sum() else None,
                         "stock_days": round(float(close.iloc[-1]) / last3 * 30, 1) if last3 > 0 else None,
                         "monthly": [{"month": str(m), "closing_stock": round(float(close[m]), 2),
                                      "purchases": round(float(purchases[m]), 2), "cogs": round(float(cogs[m]), 2),
                                      "gross_profit": round(float(gross[m]), 2),
                                      "gross_margin": round(float(gross[m] / m_rev[m]), 4) if m_rev[m] else None}
                                     for m in months]}
        else:
            if STOCK in subs:
                notes.append("Stock counts do not cover every month (or the opening stock is unknown), so bills are "
                             "used as the cost of goods.")
            add_cost(_title(payb["file"]), "Cost of Revenue", purchases, len(b),
                     f"bills before tax on their issue date ({payb['file']})")

    # ---- other operating costs, from the ledger when paid
    opex = tx[(tx["flow"] == OPEX) & ~tx["reference_id"].isin(bill_ids)]
    sales_tax, income_tax = opex["category"].str.contains(SALES_TAX_RX), opex["category"].str.contains(INCOME_TAX_RX)
    for cat, g in opex[~sales_tax & ~income_tax].groupby("category"):
        add_cost(cat, g["std_category"].mode().iat[0], by_month(g["date"], -g["amount"]), len(g), "ledger, when paid")
    m_exp = sum((c["series"] for c in costs.values()), pd.Series(0.0, index=months))

    dup = sum(h["amount"] for h in suggestions if h["current_class"] == OTHER_INCOME
              and h["suggested_class"] == OPERATING_REVENUE)
    if dup:
        notes.append(f"{fmt_money(dup, cfg.currency_symbol)} of unlabelled receipts shown as other income carry the same "
                     "narration as customer or channel receipts. Their sales are already in revenue above, so do not "
                     "add them to profit.")

    # ---- below operating profit
    interest = tx[(tx["flow"] == FINANCING) & (tx["amount"] < 0) & tx["category"].str.contains("interest", case=False)]
    loan_interest = 0.0
    if LOAN in subs:
        ln = subs[LOAN]["frame"]
        loan_interest = float(ln.loc[inside(ln["date"]), "interest"].sum())
    op = float(m_rev.sum() - m_exp.sum())
    inc_tax, int_paid = float(-opex.loc[income_tax, "amount"].sum()), float(-interest["amount"].sum())

    # unlabelled payments counted here as operating cost that the same narration elsewhere shows to be something else
    not_cost = [h for h in suggestions if h["current_class"] == OPEX
                and (h["suggested_class"] != OPEX or SALES_TAX_RX.search(h["suggested_category"])
                     or INCOME_TAX_RX.search(h["suggested_category"]))]
    effect = -sum(h["amount"] for h in not_cost)
    grouped = pd.concat(lines, ignore_index=True).groupby(["month", "stream", "party"], as_index=False)["amount"].sum()
    grouped = grouped[grouped["amount"].abs() > 0.005]
    return {
        "basis_label": "accrual basis, excluding " + getattr(cfg, "tax_name", "sales tax") + " (revenue when invoiced or ordered; cost of goods from "
                       + ("bills and stock counts" if cogs_info else "bills" if payb else "the ledger")
                       + "; other costs when paid)",
        "files": [recv["file"]] + ([payb["file"]] if payb else [])
                 + [subs[k]["file"] for k in (ORDERS, SETTLEMENTS, STOCK) if k in subs],
        "sales_tax_rate": round(rate, 4), "sales_tax_rate_basis": rate_basis,
        "monthly": [{"month": str(m), "revenue": round(float(m_rev[m]), 2), "expenses": round(float(m_exp[m]), 2)}
                    for m in months],
        "streams": [{"stream": k, "total": round(float(v.sum()), 2),
                     "monthly": {str(m): round(float(v[m]), 2) for m in months}} for k, v in streams.items()],
        "costs": [{"category": k, "std_category": c["std_category"], "transactions": c["transactions"],
                   "basis": c["basis"], "monthly": {str(m): round(float(c["series"][m]), 2) for m in months}}
                  for k, c in costs.items()],
        "weekly": weekly, "cost_of_goods": cogs_info, "gateway": gateway, "channels": channels, "ledger_channels": ledger_channels,
        "below_operating_profit": {
            "operating_profit": round(op, 2), "bank_interest_paid": round(int_paid, 2),
            "loan_interest": round(loan_interest, 2), "income_tax_paid": round(inc_tax, 2),
            "profit_after_interest_and_tax": round(op - int_paid - loan_interest - inc_tax, 2),
            "note": "before depreciation, which none of the files record"},
        "sales_tax_paid_excluded": round(float(-opex.loc[sales_tax, "amount"].sum()), 2),
        "unallocated_receipts": {"rows": int(unallocated.sum()),
                                 "amount": round(float(tx.loc[unallocated, "amount"].sum()), 2)},
        "unlabelled": {"suggestions": suggestions, "operating_profit_effect": round(effect, 2),
                       "operating_profit_if_accepted": round(op + effect, 2), "rows_affecting_profit": len(not_cost)},
        "revenue_lines": grouped.assign(amount=grouped["amount"].round(2)).to_dict(orient="records"),
        "notes": notes, "other_income_already_in_revenue": round(float(dup), 2),
    }


def _stock(subs: dict, months: pd.PeriodIndex, start: pd.Timestamp, cfg) -> tuple[float, pd.Series] | None:
    """(opening stock, closing stock by month), or None when the counts do not cover every month."""
    if STOCK not in subs:
        return None
    k = subs[STOCK]["frame"].sort_values("date")
    close = k.groupby(k["date"].dt.to_period("M"))["stock"].last().reindex(months)
    before = k[k["date"] < start]
    opening = cfg.opening_stock if cfg.opening_stock is not None else (float(before["stock"].iloc[-1]) if len(before)
                                                                      else None)
    return (float(opening), close) if opening is not None and close.notna().all() else None


__all__ = ["build_pnl", "sales_tax_labels", "settlement_base"]
