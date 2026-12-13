"""Bounced customer payments and statutory payments made after their due date.

bounced     a customer receipt followed, within reversal_window_days, by a payment of the same amount to the same customer.
            The customer still owes the money unless a later receipt replaces it.
statutory   payments whose category names a due date in the profile (e.g. gst_due_day, statutory_due_days), compared with
            that date. A due date on a day off is met on the next working day unless statutory_next_working_day is false; once
            that day is missed, lateness counts from the due date itself, as interest does."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from .classification import OPERATING_REVENUE, OPEX
from .subledgers import NAME_MATCH, name_score
from .utils import payer_name

LATE_WORDS = r"\b(?:interest|penalty|late fee|late payment|fine)\b"
CHARGE_DAYS = 3                  # bank charges this close to a reversal belong to it
# label words for the usual short names; any other name in the profile is matched as written
TAX_WORDS = {"pf": r"pf|epf|provident fund", "epf": r"pf|epf|provident fund", "esi": r"esi|esic",
             "tds": r"tds|withholding tax", "income tax": r"income tax|advance tax", "advance tax": r"income tax|advance tax",
             "payroll tax": r"payroll tax|paye"}


def _who(df: pd.DataFrame) -> pd.Series:
    return pd.Series([str(c).strip() or payer_name(d, c) for d, c in zip(df["description"], df["counterparty"].fillna(""))],
                     index=df.index, dtype=object)


def pair_bounced(tx: pd.DataFrame, window_days: int) -> list[dict[str, Any]]:
    """Pair each customer receipt with its reversal. A reversal with no category of its own takes the class of the
    receipt, so the pair nets to zero in revenue. Changes tx in place; returns the pairs."""
    if not window_days or tx.empty:
        return []
    who = _who(tx)
    receipts = tx[(tx["amount"] > 0) & (tx["flow"] == OPERATING_REVENUE)]
    cents = receipts["amount"].round().astype("int64")
    by_amount = {int(a): g.index for a, g in receipts.groupby(cents)}
    used, pairs = set(), []
    for idx, r in tx[tx["amount"] < 0].sort_values("date").iterrows():
        amt = -float(r["amount"])
        cand = [i for a in (round(amt) - 1, round(amt), round(amt) + 1) for i in by_amount.get(int(a), [])
                if i not in used and abs(float(tx.at[i, "amount"]) - amt) <= 1.0
                and pd.Timedelta(0) <= r["date"] - tx.at[i, "date"] <= pd.Timedelta(days=window_days)]
        ref = str(r["reference_id"] or "")
        same_ref = [i for i in cand if ref and str(tx.at[i, "reference_id"]) == ref]
        same_party = [i for i in cand if who[idx] and who[i] and (
            who[idx].lower() == who[i].lower() or name_score(who[i], str(r["description"])) >= NAME_MATCH)]
        # several equal receipts from one payer (an online channel) do not say which one was reversed
        hit = same_ref[-1] if same_ref else same_party[0] if len(same_party) == 1 else None
        if hit is None:
            continue
        used.add(hit)
        if r["classified_by"] == "direction-fallback":
            for c in ("category", "std_category", "flow"):
                tx.at[idx, c] = tx.at[hit, c]
            tx.at[idx, "classified_by"] = "reversal of a receipt"
        doc = str(tx.at[hit, "reference_id"] or "")
        later = receipts[(receipts["date"] >= r["date"]) & (receipts.index != hit)]
        again = later[((later["reference_id"] == doc) & (doc != "")) |
                      ((who[later.index] == who[hit]) & ((later["amount"] - amt).abs() <= 1.0))]
        near = tx[(tx["amount"] < 0) & (tx["std_category"] == "Bank & Payment Fees") & (tx.index != idx)
                  & ((tx["date"] - r["date"]).abs() <= pd.Timedelta(days=CHARGE_DAYS)) & (-tx["amount"] < 0.1 * amt)]
        pairs.append({"customer": who[hit], "amount": round(amt, 2), "received": str(tx.at[hit, "date"].date()),
                      "reversed": str(r["date"].date()), "days": int((r["date"] - tx.at[hit, "date"]).days),
                      "document": doc or None, "replaced_on": str(again["date"].min().date()) if len(again) else None,
                      "bank_charges": round(float(-near["amount"].sum()), 2),
                      "rows": [int(hit), int(idx)], "receipt": str(tx.at[hit, "description"]),
                      "reversal": str(r["description"]), "source": f"{r['source']} rows {tx.at[hit, 'source_row']} and {r['source_row']}"})
    return pairs


def _due_dates(rule: Any, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    """Every due date in the period: rule = a day of the month, or a list of MM-DD dates."""
    if isinstance(rule, (list, tuple)):
        days = [pd.Timestamp(f"{y}-{str(d)[-5:]}") for y in range(start.year, end.year + 1) for d in rule]
        return sorted(d for d in days if start <= d <= end)
    months = pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")
    return [d for m in months if start <= (d := m.to_timestamp() + pd.Timedelta(days=min(int(rule), m.days_in_month) - 1)) <= end]


def late_statutory(tx: pd.DataFrame, cfg, period: tuple[str, str]) -> list[dict[str, Any]]:
    """Statutory payments made after their due date, with the rows that record interest or a penalty for it."""
    rules = cfg.statutory_due_days or {}
    cal, start, end = cfg.calendar(), pd.Timestamp(period[0]), pd.Timestamp(period[1])
    out = []
    for name, rule in rules.items():
        words = TAX_WORDS.get(name.lower(), re.escape(name.lower()))
        rx = re.compile(rf"\b(?:{words})\b", re.I)
        labels = tx["category"].astype(str) + " | " + tx["sub_category"].fillna("").astype(str)
        rows = tx[(tx["amount"] < 0) & (tx["flow"] == OPEX) & labels.str.contains(rx)
                  & ~tx["description"].astype(str).str.contains(LATE_WORDS, case=False)]
        paid = (-rows["amount"]).groupby(rows["date"].dt.normalize()).sum().sort_index()
        if paid.empty:
            continue
        paid = paid[paid >= 0.05 * float(paid.median())]          # interest paid on its own is not a payment of tax
        dues = _due_dates(rule, start, end)
        limit = {d: cal.working_day(d) if cfg.statutory_next_working_day else d for d in dues}
        for k, due in enumerate(dues):
            since = limit[dues[k - 1]] if k else start - pd.Timedelta(days=1)
            until = limit[dues[k + 1]] if k + 1 < len(dues) else end
            on_time = paid[(paid.index > since) & (paid.index <= limit[due])]
            after = paid[(paid.index > limit[due]) & (paid.index <= until)]
            # a payment is late for this date when nothing was paid in time, and it is not simply the next one paid early
            same_month = after[after.index.to_period("M") == due.to_period("M")]
            late = same_month if len(same_month) else after.iloc[:1] if len(after) > 1 else after.iloc[:0]
            if len(on_time) or late.empty:
                continue
            when = late.index[0]
            amount = float(late.iloc[0])
            extra = tx[(tx["amount"] < 0) & ((tx["date"].dt.normalize() - when).abs() <= pd.Timedelta(days=CHARGE_DAYS))
                       & (-tx["amount"] < 0.1 * amount) & tx["description"].astype(str).str.contains(rx)
                       & tx["description"].astype(str).str.contains(LATE_WORDS, case=False)]
            out.append({"name": name, "due": str(due.date()), "due_moved_to": str(limit[due].date()) if limit[due] != due else None,
                        "paid": str(when.date()), "days_late": int((when - due).days), "amount": round(amount, 2),
                        "interest": round(float(-extra["amount"].sum()), 2), "dates_checked": len(dues)})
    return sorted(out, key=lambda x: x["paid"])


__all__ = ["pair_bounced", "late_statutory"]
