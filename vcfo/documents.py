"""Document files (invoices, bills): accrual revenue / expenses and the receivables / payables analysis.

A document file holds one row per invoice or bill: an ID, an issue date, a due date and an amount. When a
document is paid, the cash ledger points at its ID (a reference column), so the file describes money that is
already in the ledger and is not added to the money table. It is used here for:

  - accrual revenue (or expenses): each document counted on its issue date;
  - receivables (or payables): what was issued and not yet paid at the end of the period, its ageing, who
    owes it, how long collection takes and which customers have stopped paying;
  - the reconciliation  accrual revenue - increase in receivables = cash revenue.

Whether and when a document was paid comes from the ledger rows linked to it by reference (the cash is the
evidence). The document's own status / payment-date columns are only cross-checked. Receipts in the ledger
that point at no document (e.g. card or online-store sales) count on the same date under both bases.

All arithmetic is here, in Python."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classification import OPERATING_REVENUE, OPEX
from .data_roles import discover_sources, load_source, parse_money_series
from .loader import parse_dates

RECEIVABLE, PAYABLE = "receivable", "payable"
AGEING_BUCKETS = ["Not yet due", "0-30", "31-60", "61-90", "90+"]   # days past due at the end of the period
TOLERANCE = 1.0          # currency units: rounding allowed in the reconciliation

DOC_ALIASES: dict[str, list[str]] = {   # normalised header -> meaning; earlier aliases win
    "doc_id": ["invoiceid", "invoiceno", "invoicenumber", "billid", "billno", "billnumber", "documentid", "docid",
               "documentno", "documentnumber", "creditnoteid"],
    "doc_date": ["invoicedate", "billdate", "issuedate", "documentdate", "dateissued", "issuedon", "date"],
    "due_date": ["duedate", "paymentduedate", "dueon", "due"],
    "amount": ["amount", "invoiceamount", "billamount", "totalamount", "total", "grossamount", "amountdue",
               "netamount", "value"],
    "party": ["customer", "customername", "client", "clientname", "vendor", "vendorname", "supplier",
              "suppliername", "party", "partyname", "company"],
    "party_id": ["customerid", "clientid", "vendorid", "supplierid", "partyid", "accountid"],
    "doc_type": ["invoicetype", "billtype", "documenttype", "revenuetype", "type", "category", "product"],
    "status": ["paymentstatus", "status", "state"],
    "paid_date": ["paymentdate", "paiddate", "datepaid", "settledon", "settlementdate"],
}
_RECEIVABLE_PARTIES = {"customer", "customername", "client", "clientname"}
_PAYABLE_PARTIES = {"vendor", "vendorname", "supplier", "suppliername"}


def _norm(h: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(h).lower())


def map_columns(columns) -> dict[str, str]:
    normed = {c: _norm(c) for c in columns}
    found: dict[str, str] = {}
    for canon, aliases in DOC_ALIASES.items():
        for a in aliases:
            hit = next((c for c, n in normed.items() if n == a and c not in found.values()), None)
            if hit is not None:
                found[canon] = hit
                break
    return found


# ===================================================================================== loading

def load_documents(input_dir: Path, roles: dict | None, payments: pd.DataFrame | None,
                   date_format: str = "auto") -> list[dict[str, Any]]:
    """Find invoice / bill files. payments: ledger rows with a reference_id (any date)."""
    entries = {e["file"]: e for e in (roles or {}).get("files", [])}
    pay = payments if payments is not None else pd.DataFrame(columns=["date", "amount", "reference_id"])
    out = []
    for src in discover_sources(Path(input_dir)):
        e = entries.get(src.name)
        if e and e["role"] not in ("TRANSACTIONAL", "NEEDS_REVIEW"):
            continue
        frame, _ = load_source(src)
        if frame is None or frame.empty:
            continue
        cmap = map_columns(frame.columns)
        if not {"doc_id", "doc_date", "due_date", "amount"} <= set(cmap):
            continue
        ids = frame[cmap["doc_id"]].astype(str).str.strip()
        linked = pay[pay["reference_id"].isin(set(ids))]
        if len(linked):
            kind = RECEIVABLE if linked["amount"].sum() > 0 else PAYABLE
            kind_basis = (f"{len(linked)} ledger row(s) reference its IDs and the money moves "
                          f"{'in' if kind == RECEIVABLE else 'out'}")
        elif "party" in cmap and _norm(cmap["party"]) in _RECEIVABLE_PARTIES | _PAYABLE_PARTIES:
            kind = RECEIVABLE if _norm(cmap["party"]) in _RECEIVABLE_PARTIES else PAYABLE
            kind_basis = f"no ledger row references it; party column '{cmap['party']}'"
        else:
            continue
        doc_date, _ = parse_dates(frame[cmap["doc_date"]], date_format)
        due, _ = parse_dates(frame[cmap["due_date"]], date_format)

        def text(key: str) -> pd.Series:
            return (frame[cmap[key]].fillna("").astype(str).str.strip() if key in cmap
                    else pd.Series("", index=frame.index))

        df = pd.DataFrame({
            "doc_id": ids, "doc_date": doc_date, "due_date": due,
            "amount": parse_money_series(frame[cmap["amount"]]).abs(),
            "party": text("party"), "party_id": text("party_id"), "doc_type": text("doc_type"),
            "status": text("status"),
            "paid_date_file": (parse_dates(frame[cmap["paid_date"]], date_format)[0] if "paid_date" in cmap
                               else pd.Series(pd.NaT, index=frame.index)),
        })
        df["party"] = df["party"].where(df["party"] != "", df["party_id"])
        bad = df["doc_date"].isna() | df["amount"].isna() | (df["amount"] == 0)
        df["due_date"] = df["due_date"].fillna(df["doc_date"])
        out.append({"file": src.name, "kind": kind, "kind_basis": kind_basis, "columns": cmap,
                    "frame": df[~bad].reset_index(drop=True), "rows_dropped": int(bad.sum()),
                    "linked_ledger_rows": int(len(linked))})
    return out


# ===================================================================================== analysis

def _months(start: pd.Timestamp, end: pd.Timestamp) -> pd.PeriodIndex:
    return pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")


def analyse_documents(doc: dict[str, Any], payments: pd.DataFrame, tx: pd.DataFrame, period: tuple[str, str],
                      stopped_paying_days: int = 60) -> dict[str, Any]:
    """Accrual figures, ageing and collection for one document file.

    payments: ledger rows with a reference (any date); tx: the clean in-period ledger (with flow classes)."""
    kind = doc["kind"]
    sign = 1 if kind == RECEIVABLE else -1
    flow = OPERATING_REVENUE if kind == RECEIVABLE else OPEX
    start = pd.Timestamp(period[0])
    end = pd.Timestamp(period[1])
    end_excl = end + pd.Timedelta(days=1)
    months = _months(start, end)
    d = doc["frame"].copy()
    ids = set(d["doc_id"])

    pay = payments[payments["reference_id"].isin(ids)].copy()
    pay["settles"] = sign * pay["amount"]                       # + = pays the document
    pay = pay[pay["date"] < end_excl]

    def settled_before(cutoff: pd.Timestamp) -> pd.Series:
        return pay[pay["date"] < cutoff].groupby("reference_id")["settles"].sum()

    def outstanding_at(cutoff: pd.Timestamp) -> pd.Series:
        issued = d[d["doc_date"] < cutoff].set_index("doc_id")["amount"]
        paid = settled_before(cutoff).reindex(issued.index, fill_value=0.0)
        return (issued - paid).clip(lower=0.0)

    opening = outstanding_at(start)
    closing = outstanding_at(end_excl)
    opening_total, closing_total = float(opening.sum()), float(closing.sum())

    # ---- accrual vs cash
    in_period = d[(d["doc_date"] >= start) & (d["doc_date"] < end_excl)]
    linked_in_period = tx[tx["reference_id"].isin(ids)] if "reference_id" in tx else tx.iloc[0:0]
    undocumented = tx[(tx["flow"] == flow) & ~(tx["reference_id"].isin(ids) if "reference_id" in tx else False)]
    accrual_documented = float(in_period["amount"].sum())
    cash_documented = float(sign * linked_in_period["amount"].sum())
    undocumented_total = float(sign * undocumented["amount"].sum())
    wrong_class = linked_in_period[linked_in_period["flow"] != flow]
    accrual_total = accrual_documented + undocumented_total
    cash_total = float(sign * tx.loc[tx["flow"] == flow, "amount"].sum())
    change = closing_total - opening_total

    acc_m = in_period.groupby(in_period["doc_date"].dt.to_period("M"))["amount"].sum()
    und_m = undocumented.groupby("month")["amount"].sum() * sign
    und_m.index = pd.PeriodIndex(und_m.index.astype(str), freq="M")
    cash_m = tx[tx["flow"] == flow].groupby("month")["amount"].sum() * sign
    cash_m.index = pd.PeriodIndex(cash_m.index.astype(str), freq="M")
    monthly = []
    prev_out = opening_total
    for m in months:
        out_m = float(outstanding_at((m + 1).to_timestamp()).sum()) if m != months[-1] else closing_total
        a = float(acc_m.get(m, 0.0)) + float(und_m.get(m, 0.0))
        monthly.append({"month": str(m), "accrual": round(a, 2), "cash": round(float(cash_m.get(m, 0.0)), 2),
                        "documented_accrual": round(float(acc_m.get(m, 0.0)), 2),
                        "outstanding_end": round(out_m, 2), "change_in_outstanding": round(out_m - prev_out, 2)})
        prev_out = out_m

    by_type = (in_period.assign(t=in_period["doc_type"].replace("", "Documented"))
               .groupby("t")["amount"].sum().sort_values(ascending=False))
    und_by_cat = (undocumented.groupby("category")["amount"].sum() * sign).sort_values(ascending=False)
    streams = ([{"stream": f"{k} (documents)", "total": round(float(v), 2)} for k, v in by_type.items()]
               + [{"stream": f"{k} (no document; counted when paid)", "total": round(float(v), 2)}
                  for k, v in und_by_cat.items()])

    result: dict[str, Any] = {
        "file": doc["file"], "kind": kind, "kind_basis": doc["kind_basis"], "documents": int(len(d)),
        "documents_in_period": int(len(in_period)), "rows_dropped": doc["rows_dropped"],
        "as_of": str(end.date()),
        "accrual_vs_cash": {
            "accrual_total": round(accrual_total, 2), "cash_total": round(cash_total, 2),
            "difference": round(accrual_total - cash_total, 2),
            "documented_accrual": round(accrual_documented, 2), "documented_cash": round(cash_documented, 2),
            "undocumented_same_both_bases": round(undocumented_total, 2),
            "opening_outstanding": round(opening_total, 2), "closing_outstanding": round(closing_total, 2),
            "change_in_outstanding": round(change, 2),
            "reconciles": bool(abs(accrual_total - change - cash_total) <= TOLERANCE),
            "reconciliation_gap": round(accrual_total - change - cash_total, 2),
            "linked_rows_in_other_classes": int(len(wrong_class)),
            "explanation": (
                f"{'Accrual revenue' if kind == RECEIVABLE else 'Accrual expenses'} counts documents on their issue "
                "date; cash counts them when paid. The difference is the change in the amount outstanding "
                "between the start and the end of the period. Items with no document count on the same date "
                "under both bases."),
        },
        "streams": streams,
        "monthly": monthly,
    }

    # ---- ageing at the end of the period
    open_docs = d.set_index("doc_id").loc[closing[closing > 0.005].index].copy()
    open_docs["outstanding"] = closing[closing > 0.005]
    dpd = (end.normalize() - open_docs["due_date"]).dt.days
    open_docs["days_past_due"] = dpd
    open_docs["bucket"] = pd.cut(dpd, [-10**9, 0, 30, 60, 90, 10**9], labels=AGEING_BUCKETS)
    ageing = [{"bucket": b, "documents": int((open_docs["bucket"] == b).sum()),
               "amount": round(float(open_docs.loc[open_docs["bucket"] == b, "outstanding"].sum()), 2)}
              for b in AGEING_BUCKETS]
    overdue = open_docs[open_docs["days_past_due"] > 0]
    result["ageing"] = ageing
    result["outstanding_total"] = round(closing_total, 2)
    result["overdue_total"] = round(float(overdue["outstanding"].sum()), 2)

    # ---- collection speed: documents fully paid inside the period
    paid_on = {}
    for ref, g in pay.sort_values("date").groupby("reference_id"):
        amt = float(d.loc[d["doc_id"] == ref, "amount"].iloc[0]) if (d["doc_id"] == ref).any() else None
        if amt is None:
            continue
        cum = g["settles"].cumsum()
        hit = g.loc[cum >= amt - TOLERANCE, "date"]
        if len(hit):
            paid_on[ref] = hit.iloc[0]
    settled = d[d["doc_id"].isin(paid_on)].copy()
    settled["paid_on"] = settled["doc_id"].map(paid_on)
    settled = settled[(settled["paid_on"] >= start) & (settled["paid_on"] < end_excl)]
    days = (settled["paid_on"] - settled["doc_date"]).dt.days
    late = (settled["paid_on"] - settled["due_date"]).dt.days
    recent = settled["paid_on"] >= end_excl - pd.DateOffset(months=6)
    w = settled["amount"]
    result["collection"] = {
        "documents_paid_in_period": int(len(settled)),
        "average_days_to_collect": round(float(days.mean()), 1) if len(days) else None,
        "amount_weighted_days_to_collect": round(float((days * w).sum() / w.sum()), 1) if w.sum() else None,
        "average_days_to_collect_last_6m": round(float(days[recent].mean()), 1) if recent.any() else None,
        "median_days_to_collect": round(float(days.median()), 1) if len(days) else None,
        "share_paid_after_due_date": round(float((late > 0).mean()), 4) if len(late) else None,
        "average_days_late_when_late": round(float(late[late > 0].mean()), 1) if (late > 0).any() else None,
    }

    # ---- by party: overdue, last payment, stopped paying
    party_of = d.set_index("doc_id")["party"]
    pay_party = pay.assign(party=pay["reference_id"].map(party_of))
    last_paid = pay_party[pay_party["settles"] > 0].groupby("party")["date"].max()
    rows = []
    for party, g in overdue.groupby("party"):
        lp = last_paid.get(party)
        since = int((end.normalize() - lp.normalize()).days) if lp is not None and not pd.isna(lp) else None
        rows.append({"party": party, "overdue": round(float(g["outstanding"].sum()), 2),
                     "documents_overdue": int(len(g)), "oldest_days_past_due": int(g["days_past_due"].max()),
                     "last_payment": str(lp.date()) if lp is not None and not pd.isna(lp) else None,
                     "days_since_last_payment": since,
                     "last_document": str(d.loc[d["party"] == party, "doc_date"].max().date())})
    rows.sort(key=lambda r: -r["overdue"])
    result["top_overdue"] = rows[:10]
    result["overdue_parties"] = len(rows)
    def stopped(r: dict) -> bool:
        if r["days_since_last_payment"] is None:      # never paid: only once the oldest bill is long overdue
            return r["oldest_days_past_due"] >= stopped_paying_days
        return r["days_since_last_payment"] >= stopped_paying_days

    result["stopped_paying"] = sorted([r for r in rows if stopped(r)],
                                      key=lambda r: -(r["days_since_last_payment"] or r["oldest_days_past_due"]))
    result["stopped_paying_rule"] = (f"has overdue documents and no payment in the last {stopped_paying_days} days "
                                     f"of the period (a customer who never paid: oldest document {stopped_paying_days}+ "
                                     "days overdue)")

    # ---- cross-check against the document's own status / payment date
    file_paid = d["paid_date_file"].notna()
    ledger_paid = d["doc_id"].isin(paid_on)
    both = d[file_paid & ledger_paid]
    result["cross_check"] = {
        "paid_per_file": int(file_paid.sum()), "paid_per_ledger": int(ledger_paid.sum()),
        "paid_in_file_not_in_ledger": int((file_paid & ~ledger_paid).sum()),
        "paid_in_ledger_not_in_file": int((~file_paid & ledger_paid).sum()),
        "payment_dates_differ": int((both["paid_date_file"].dt.normalize()
                                     != both["doc_id"].map(paid_on).dt.normalize()).sum()),
    }
    return result


def analyse_all(docs: list[dict[str, Any]], payments: pd.DataFrame | None, tx: pd.DataFrame,
                period: tuple[str, str], stopped_paying_days: int = 60) -> dict[str, Any]:
    """{"receivables": analysis | None, "payables": analysis | None, "files": [...]} - one file per kind
    (the one with the most documents)."""
    pay = payments if payments is not None else pd.DataFrame(columns=["date", "amount", "reference_id"])
    out: dict[str, Any] = {"receivables": None, "payables": None,
                           "files": [{"file": x["file"], "kind": x["kind"], "basis": x["kind_basis"],
                                      "documents": int(len(x["frame"]))} for x in docs]}
    for kind, key in ((RECEIVABLE, "receivables"), (PAYABLE, "payables")):
        cands = [x for x in docs if x["kind"] == kind]
        if cands:
            best = max(cands, key=lambda x: len(x["frame"]))
            out[key] = analyse_documents(best, pay, tx, period, stopped_paying_days)
    return out


__all__ = ["load_documents", "analyse_documents", "analyse_all", "map_columns", "AGEING_BUCKETS",
           "RECEIVABLE", "PAYABLE"]
