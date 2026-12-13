"""Receivable, stock and payable days, judged against what is normal for the time of year.

Days = balance at the end of the month / the last 3 months of sales, cost of goods or bills x the days in them.
Normal = the same month last year when the history reaches back that far (stock and credit are seasonal), otherwise the
middle 80% of the earlier months; in both cases within working_capital_tolerance. The money involved is the number of
days outside the normal level x the daily flow."""
from __future__ import annotations

from typing import Any

import pandas as pd

from .utils import month_label

MIN_DAYS = 5                     # a difference smaller than this many days is never outside normal
MIN_MONTHS = 6                   # earlier months needed to say what is normal without last year


def _days(balance: pd.Series, flow: pd.Series) -> tuple[pd.Series, pd.Series]:
    f = flow.rolling(3).sum()
    length = pd.Series([sum(m.days_in_month for m in pd.period_range(p - 2, p, freq="M")) for p in flow.index], index=flow.index)
    per_day = (f / length).where(f > 0)
    return balance / per_day, per_day


def _judge(name: str, balance: pd.Series, flow: pd.Series, tolerance: float, of: str) -> dict[str, Any] | None:
    days, per_day = _days(balance, flow)
    days = days.dropna()
    if days.empty or days.index[-1] != balance.index[-1]:
        return None
    now, m = float(days.iloc[-1]), days.index[-1]
    earlier = days.iloc[:-1]
    if m - 12 in days.index:
        usual = float(days[m - 12])
        low, high, against = usual * (1 - tolerance), usual * (1 + tolerance), f"the same month last year ({month_label(m - 12)})"
    elif len(earlier) >= MIN_MONTHS:
        usual = float(earlier.median())
        low = min(float(earlier.quantile(0.1)), usual * (1 - tolerance))
        high = max(float(earlier.quantile(0.9)), usual * (1 + tolerance))
        against = f"the {len(earlier)} earlier months"
    else:
        return None
    low, high = max(min(low, usual - MIN_DAYS), 0.0), max(high, usual + MIN_DAYS)
    state = "above" if now > high else "below" if now < low else "normal"
    return {"metric": name, "of": of, "month": str(m), "days": round(now, 1), "usual_days": round(usual, 1),
            "change": round(now / usual - 1, 4) if usual > 0 else None, "normal_range": [round(low, 1), round(high, 1)], "compared_with": against, "state": state,
            "balance": round(float(balance.iloc[-1]), 2), "per_day": round(float(per_day.iloc[-1]), 2),
            "amount_outside_usual": round(abs(now - usual) * float(per_day.iloc[-1]), 2) if state != "normal" else 0.0,
            "monthly": {str(k): round(float(v), 1) for k, v in days.items()}}


def measure(documents: dict[str, Any], tolerance: float) -> list[dict[str, Any]]:
    """One entry per item whose data exists: receivables, stock, payables."""
    out = []

    def series(rows: list[dict], key: str) -> pd.Series:
        return pd.Series({pd.Period(r["month"], freq="M"): float(r[key] or 0.0) for r in rows}, dtype=float)

    for key, name, of in (("receivables", "receivable", "invoiced sales"), ("payables", "payable", "supplier bills")):
        a = documents.get(key)
        if a and len(a.get("monthly") or []) >= 3:
            out.append(_judge(name, series(a["monthly"], "outstanding_end"), series(a["monthly"], "documented_accrual"),
                              tolerance, of))
    cg = (documents.get("pnl") or {}).get("cost_of_goods")
    if cg:
        out.append(_judge("stock", series(cg["monthly"], "closing_stock"), series(cg["monthly"], "cogs"), tolerance,
                          "cost of goods sold"))
    tax = (documents.get("sales_tax") or {}).get("cash", "")
    for x in out:
        if x:                        # invoices and bills include the sales tax; stock is counted at cost, before it
            x["tax"] = tax if x["metric"] != "stock" else ""
    return [x for x in out if x]


__all__ = ["measure"]
