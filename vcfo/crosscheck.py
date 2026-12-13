"""Findings that only appear when the files are compared with each other.

Each finding states the files compared, the measured amount and what to do. Tests run only when the files they need
are present. Nothing here changes a figure elsewhere; all arithmetic is in Python."""
from __future__ import annotations

from typing import Any

import pandas as pd

from .accrual import settlement_base
from .analytics import robust_z
from .classification import OPEX
from .subledgers import EMPLOYEES, LOAN, SETTLEMENTS
from .utils import fmt_money, fmt_pct, month_label, payer_name

LEAVER_GRACE_DAYS = 31      # pay in arrears: the last month worked is paid in the following month
SPLIT_FLOOR = 0.90          # payments from this share of the approval limit up to the limit count as "just under"
SPLIT_MIN, SPLIT_DAYS = 3, 7
MARGIN_GAP = 0.05           # a gross margin this many points below the usual month is examined
SUMMARY_MIN_AGREE = 0.70    # a summary column agreeing with the files in this share of periods is comparable
SEVERITY = {"high": 0, "medium": 1, "low": 2}


def _finding(kind: str, severity: str, title: str, detail: str, action: str, files: list[str], amount: float = 0.0,
             impact_kind: str | None = None, confidence: float = 0.0, items: list | None = None,
             impact: str | None = None) -> dict[str, Any]:
    return {"kind": kind, "severity": severity, "title": title, "detail": detail, "action": action,
            "files": list(dict.fromkeys(files)), "amount": round(float(amount), 2), "impact_kind": impact_kind,
            "confidence": confidence, "items": items or [], "impact": impact}


def _overpaid_bills(payb: dict | None, ledger: str, s: str, inc: str = "") -> list[dict]:
    rows = (payb or {}).get("overpaid") or []
    if not rows:
        return []
    tot = sum(r["amount"] for r in rows)
    return [_finding("overpaid_bills", "high", "Supplier bills paid twice or overpaid",
                     f"{fmt_money(tot, s)}{inc} paid beyond the bill value: "
                     + "; ".join(f"{r['doc_id']} ({r['party']}), {r['payments']} payments, {fmt_money(r['amount'], s)} "
                                 f"too much, last on {r['last_payment']}" for r in rows[:5]) + ".",
                     "Ask the supplier for a refund or set the amount off against the next bill.",
                     [payb["file"], ledger], tot, "one-off recovery", 0.8, rows)]


def _short_settlements(sub: dict | None, tx: pd.DataFrame, end: pd.Timestamp, ledger: str, s: str, inc: str = "") -> list[dict]:
    if not sub:
        return []
    got = tx[tx["linked_file"] == sub["file"]].groupby("reference_id")["amount"].sum()
    if got.empty:
        return []
    due = sub["frame"][sub["frame"]["date"] <= end]
    short = due["net"] - due["id"].map(got).fillna(0.0)
    rows = [{"id": i, "expected": round(float(n), 2), "received": round(float(n - g), 2), "short": round(float(g), 2),
             "payout_date": str(d.date())}
            for i, n, g, d in zip(due["id"], due["net"], short, due["date"]) if g > max(1.0, 0.01 * abs(n))]
    if not rows:
        return []
    tot = sum(r["short"] for r in rows)
    return [_finding("short_settlements", "high", f"{settlement_base(sub['file'])} payouts received short",
                     f"{fmt_money(tot, s)}{inc} less than the settlement statements: "
                     + "; ".join(f"{r['id']} due {r['payout_date']}, {fmt_money(r['expected'], s)} expected, "
                                 f"{fmt_money(r['received'], s)} received" for r in rows[:5]) + ".",
                     f"Raise a payout dispute, quoting {', '.join(r['id'] for r in rows[:5])}.",
                     [sub["file"], ledger], tot, "one-off recovery", 0.7, rows)]


def _payroll(sub: dict | None, tx: pd.DataFrame, ledger: str, s: str) -> list[dict]:
    if not sub:
        return []
    e = sub["frame"].drop_duplicates("id").set_index("id")
    pay = tx[(tx["linked_file"] == sub["file"]) & (tx["amount"] < 0)].copy()
    if pay.empty:
        return []
    pay["paid"], out = -pay["amount"], []
    if "exit" in e:
        last = pay["reference_id"].map(e["exit"]) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=LEAVER_GRACE_DAYS)
        late = pay[pay["date"] > last]
        if len(late):
            g = late.groupby("reference_id")["paid"].agg(["sum", "size"])
            out.append(_finding(
                "paid_after_exit", "high", "Salary paid to people who have left",
                f"{fmt_money(late['paid'].sum(), s)} paid after the last month worked: "
                + "; ".join(f"{i} left {e.at[i, 'exit'].date()}, {int(r['size'])} later payment(s) totalling "
                            f"{fmt_money(r['sum'], s)}" for i, r in g.iterrows()) + ".",
                "Stop the payments, confirm the exit date, recover the money and check who approved payroll.",
                [sub["file"], ledger], late["paid"].sum(), "one-off recovery", 0.6,
                [{"id": r.reference_id, "date": str(r.date.date()), "amount": round(float(r.paid), 2)}
                 for r in late.itertuples()]))
    rate = pay["reference_id"].map(e["pay"])
    above = pay[pay["paid"] > rate * 1.01]
    if len(above):
        extra = float((above["paid"] - rate[above.index]).sum())
        rise = float((above["paid"] / rate[above.index] - 1).median())
        out.append(_finding(
            "pay_above_master", "low", "Pay is above the employee file",
            f"{above['reference_id'].nunique()} people have been paid more than their recorded monthly pay since "
            f"{month_label(above['month'].min())} (typically {fmt_pct(rise, 0, True)}, {fmt_money(extra, s)} in total).",
            "Confirm the pay rise was approved and update the employee file.", [sub["file"], ledger], extra))
    return out


def _split_payments(limit: float | None, tx: pd.DataFrame, ledger: str, s: str, inc: str = "") -> list[dict]:
    if not limit:
        return []
    paid = tx[tx["amount"] < 0]
    who = pd.Series([payer_name(a, b) for a, b in zip(paid["description"], paid["counterparty"])], index=paid.index,
                    dtype=object)
    near = paid[(paid["flow"] == OPEX) & (paid["linked_file"] == "") & (-paid["amount"] < limit)
                & (-paid["amount"] >= SPLIT_FLOOR * limit)].sort_values("date")
    out = []
    for name, g in near.groupby(who[near.index]):
        window = max((g[g["date"].between(d, d + pd.Timedelta(days=SPLIT_DAYS))] for d in g["date"]), key=len)
        if len(window) < SPLIT_MIN:
            continue
        tot = float(-window["amount"].sum())
        only = int((who == name).sum()) == len(window)
        out.append(_finding(
            "split_payments", "high", "Payments that look split to stay under the approval limit",
            f"{len(window)} payments to {name} between {window['date'].min().date()} and {window['date'].max().date()}, "
            f"each just under the {fmt_money(limit, s)} limit ({', '.join(fmt_money(-a, s) for a in window['amount'])}), "
            f"together {fmt_money(tot, s)}{inc}" + ("; this payee appears at no other time." if only else "."),
            "Ask for the invoices, proof of delivery and who ordered; approve by supplier total, not per payment.",
            [ledger, "company_profile.json"], tot, None, 0.0,
            [{"date": str(r.date.date()), "amount": round(float(r.amount), 2), "description": r.description}
             for r in window.itertuples()]))
    return out


def _bounced(rows: list[dict], ledger: str, window: int, s: str, inc: str = "") -> list[dict]:
    """Customer receipts taken back by the bank: still owed unless a later receipt replaced them."""
    if not rows:
        return []
    owed = [r for r in rows if not r["replaced_on"]]
    new = [r for r in owed if not r["document"]]      # with an invoice the debt is already in receivables
    charges = sum(r["bank_charges"] for r in rows)
    tot = sum(r["amount"] for r in rows)
    who = ", ".join(dict.fromkeys(r["customer"] for r in (owed or rows)))
    return [_finding(
        "bounced_payments", "medium" if owed else "low", "Customer payments that bounced",
        f"{len(rows)} receipt(s) worth {fmt_money(tot, s)}{inc} reversed within {window} days: "
        + "; ".join(f"{r['customer']}, {fmt_money(r['amount'], s)} received {r['received']} and returned {r['reversed']}"
                    + (f", paid again {r['replaced_on']}" if r["replaced_on"] else ", not paid since")
                    + (f" (invoice {r['document']})" if r["document"] else "") for r in rows[:6])
        + (f". Bank charges: {fmt_money(charges, s)}" if charges else "") + ".",
        (f"Collect {fmt_money(sum(r['amount'] for r in owed), s)} from {who} by bank transfer, and recover the bank charges." if owed
         else f"Nothing is owed. Ask {who} to pay by bank transfer, and recover the bank charges."),
        [ledger], sum(r["amount"] for r in new) if new else tot, "one-off recovery" if new else None, 0.5 if new else 0.0, rows,
        None if new else f"{fmt_money(charges, s)} of bank charges to recover" if charges else "Fewer returned payments")]


def _late_statutory(rows: list[dict], ledger: str, s: str) -> list[dict]:
    if not rows:
        return []
    interest = sum(r["interest"] for r in rows)
    return [_finding(
        "late_statutory", "medium", "Statutory payments made after the due date",
        "; ".join(f"{r['name']} of {fmt_money(r['amount'], s)} due {r['due']}"
                  + (f" (a day off, so {r['due_moved_to']} was still in time)" if r["due_moved_to"] else "")
                  + f" was paid {r['paid']}, {r['days_late']} days late"
                  + (f", with {fmt_money(r['interest'], s)} of interest" if r["interest"] else "") for r in rows[:6])
        + f". {rows[0]['dates_checked']} due dates checked for {rows[0]['name']}.",
        "Set the money aside before the due date, and check that interest was paid for every late day.",
        [ledger, "company_profile.json"], interest or sum(r["amount"] for r in rows), None, 0.0, rows,
        f"{fmt_money(interest, s)} of interest paid so far" if interest else "Avoids interest and penalties")]


def _margin(pnl: dict | None, s: str, exc: str = "") -> list[dict]:
    cg = (pnl or {}).get("cost_of_goods")
    if not cg:
        return []
    gm = pd.Series({m["month"]: m["gross_margin"] for m in cg["monthly"]}, dtype=float).dropna()
    if len(gm) < 6:
        return []
    rev = {m["month"]: m["revenue"] for m in pnl["monthly"]}
    usual, out = float(gm.median()), []
    for (m, v), z in zip(gm.items(), robust_z(gm.to_numpy())):
        if v < usual - MARGIN_GAP and z <= -3:
            lost = (usual - v) * float(rev[m])
            out.append(_finding(
                "margin_outlier", "high", "Unexplained fall in gross margin",
                f"Gross margin was {fmt_pct(v)} in {month_label(m)} against a usual {fmt_pct(usual)}: about "
                f"{fmt_money(lost, s)}{exc} more stock left the books than that month's sales explain.",
                "Recheck that month's closing stock count and look for damage, theft, unrecorded sales or a purchase "
                "booked in the wrong month.", pnl["files"], lost))
    return out


def _loan(sub: dict | None, tx: pd.DataFrame, end: pd.Timestamp, ledger: str, s: str) -> list[dict]:
    if not sub:
        return []
    start = tx["date"].min()
    due = sub["frame"][(sub["frame"]["date"] >= start) & (sub["frame"]["date"] <= end)].sort_values("date")
    missed, used = [], set()
    for r in due.itertuples():
        m = tx[((tx["amount"] + r.emi).abs() <= 1.0) & (tx["date"] >= r.date - pd.Timedelta(days=5))
               & (tx["date"] <= r.date + pd.Timedelta(days=15)) & ~tx.index.isin(used)]
        if len(m):
            used.add(m.index[0])
        else:
            missed.append({"due": str(r.date.date()), "amount": round(float(r.emi), 2)})
    if not missed:
        return []
    return [_finding("missed_instalments", "high", "Loan instalments not found in the bank",
                     f"{len(missed)} of {len(due)} instalments due have no matching payment: "
                     + ", ".join(f"{x['due']} {fmt_money(x['amount'], s)}" for x in missed[:6]) + ".",
                     "Confirm with the lender whether these were paid from another account.",
                     [sub["file"], ledger], sum(x["amount"] for x in missed), None, 0.0, missed)]


def _summaries(rec: dict | None, pnl: dict | None, s: str) -> list[dict]:
    """Months in which a summary (MIS) differs from the files behind it, for columns that otherwise agree."""
    out = []
    for f in (rec or {}).get("files", []):
        for c in f.get("columns", []):
            if not c["cells"] > c["reproduced"] >= SUMMARY_MIN_AGREE * c["cells"]:
                continue
            bad = [u for u in rec["unreproduced"] if u["file"] == f["file"] and u["column"] == c["column"]]
            if bad:
                # costs counted here when paid and in the summary when due differ by timing, so they prove nothing
                timing = any(w in c["matched_by"] for w in ("expenses", "operating profit"))
                gap = sum(abs(u["summary_value"] - u["ledger_value"]) for u in bad)
                out.append(_finding(
                    "summary_mismatch", "low" if timing else "medium", f"{f['file']}: {c['column']} differs from the source files",
                    f"{c['reproduced']} of {c['cells']} periods agree with '{c['matched_by']}'. Not "
                    + "; ".join(f"{month_label(u['period'])}: {fmt_money(u['summary_value'], s)} reported, "
                                f"{fmt_money(u['ledger_value'], s)} in the files (difference "
                                f"{fmt_money(u['summary_value'] - u['ledger_value'], s)})" for u in bad[:4]) + ".",
                    "Likely timing: running costs are counted here when paid. Confirm the report's accruals." if timing else
                    "Find the entry behind the difference and correct the report; none of the files supports it.",
                    [f["file"], *(pnl or {}).get("files", [])], gap, None, 0.0, bad))
    # one wrong total also breaks the subtotals built on it: keep the first column for each set of periods
    seen, kept = set(), []
    for x in out:
        key = (x["files"][0], tuple(u["period"] for u in x["items"]), round(x["amount"]))
        if key not in seen:
            seen.add(key)
            kept.append(x)
    return kept


def findings(documents: dict[str, Any], subs: dict[str, dict[str, Any]], tx: pd.DataFrame, period: tuple[str, str],
             cfg, rec: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    s, end = cfg.currency_symbol, pd.Timestamp(period[1])
    ledger = ", ".join(sorted(tx["source"].unique()))
    pnl, tax = documents.get("pnl"), documents.get("sales_tax") or {}
    inc, exc = tax.get("cash", ""), tax.get("reporting", "")
    out = [*_overpaid_bills(documents.get("payables"), ledger, s, inc),
           *_short_settlements(subs.get(SETTLEMENTS), tx, end, ledger, s, inc),
           *_payroll(subs.get(EMPLOYEES), tx, ledger, s), *_split_payments(cfg.approval_limit, tx, ledger, s, inc),
           *_bounced(documents.get("bounced") or [], ledger, getattr(cfg, "reversal_window_days", 30), s, inc),
           *_late_statutory(documents.get("late_statutory") or [], ledger, s),
           *_margin(pnl, s, exc), *_loan(subs.get(LOAN), tx, end, ledger, s), *_summaries(rec, pnl, s)]
    return sorted(out, key=lambda x: (SEVERITY[x["severity"]], -x["amount"]))


def loan_position(subs: dict[str, dict[str, Any]], end: pd.Timestamp) -> dict[str, Any] | None:
    """Balance left on the loan and the instalments still to come."""
    if LOAN not in subs:
        return None
    ln = subs[LOAN]["frame"].sort_values("date")
    past, future = ln[ln["date"] <= end], ln[ln["date"] > end]
    return {"file": subs[LOAN]["file"], "instalments_due_to_date": int(len(past)), "instalments_left": int(len(future)),
            "principal_outstanding": round(float(future["principal"].sum()), 2),
            "principal_to_date": round(float(past["principal"].sum()), 2),
            "interest_to_date": round(float(past["interest"].sum()), 2),
            "future_by_month": {str(m): round(float(v), 2) for m, v in
                                future.groupby(future["date"].dt.to_period("M"))["emi"].sum().items()},
            "instalment_amounts": sorted({round(float(x), 2) for x in ln["emi"]})}


__all__ = ["findings", "loan_position"]
