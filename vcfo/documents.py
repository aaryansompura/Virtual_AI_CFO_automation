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
from .utils import payer_name

RECEIVABLE, PAYABLE = "receivable", "payable"
AGEING_BUCKETS = ["Not yet due", "0-30", "31-60", "61-90", "90+"]   # days past due at the end of the period
TOLERANCE = 1.0          # currency units: rounding allowed in the reconciliation

DOC_ALIASES: dict[str, list[str]] = {   # normalised header -> meaning; earlier aliases win
    "doc_id": ["invoiceid", "invoiceno", "invoicenumber", "billid", "billno", "billnumber", "documentid", "docid",
               "documentno", "documentnumber", "creditnoteid", "invno", "invid", "voucherno"],
    "doc_date": ["invoicedate", "billdate", "issuedate", "documentdate", "dateissued", "issuedon", "invdt", "invdate", "billdt",
                 "date"],
    "due_date": ["duedate", "paymentduedate", "dueon", "due"],
    "terms": ["termsdays", "creditdays", "paymentterms", "terms"],     # days from the issue date to the due date
    "amount": ["amount", "invoiceamount", "billamount", "invoicevalue", "billvalue", "invoicetotal", "billtotal",
               "totalamount", "total", "grossamount", "amountdue", "netamount", "value"],
    "net": ["taxablevalue", "taxableamount", "amountbeforetax", "nettaxable", "subtotal"],   # before sales tax
    "against": ["againstinvoice", "againstbill", "originalinvoice", "creditedinvoice"],
    "remarks": ["remarks", "remark", "notes", "note", "comments"],
    "party": ["customer", "customername", "client", "clientname", "vendor", "vendorname", "supplier",
              "suppliername", "party", "partyname", "company"],
    "party_id": ["customerid", "clientid", "vendorid", "supplierid", "partyid", "accountid"],
    "doc_type": ["invoicetype", "billtype", "documenttype", "revenuetype", "type", "category", "product"],
    "status": ["paymentstatus", "status", "state"],
    "paid_date": ["paymentdate", "paidon", "paiddate", "datepaid", "settledon", "settlementdate"],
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
    """Find invoice / bill files and decide whether each is receivable or payable.
    payments: ledger rows with a reference_id (any date)."""
    pay = payments if payments is not None else pd.DataFrame(columns=["date", "amount", "reference_id"])
    out = []
    for doc in read_documents(input_dir, roles, date_format):
        cmap = doc["columns"]
        linked = pay[pay["reference_id"].isin(set(doc["frame"]["doc_id"]))]
        if len(linked):
            kind = RECEIVABLE if linked["amount"].sum() > 0 else PAYABLE
            kind_basis = (f"{len(linked)} ledger row(s) reference its IDs and the money moves "
                          f"{'in' if kind == RECEIVABLE else 'out'}")
        elif "party" in cmap and _norm(cmap["party"]) in _RECEIVABLE_PARTIES | _PAYABLE_PARTIES:
            kind = RECEIVABLE if _norm(cmap["party"]) in _RECEIVABLE_PARTIES else PAYABLE
            kind_basis = f"no ledger row references it; party column '{cmap['party']}'"
        else:
            continue
        out.append({**doc, "kind": kind, "kind_basis": kind_basis, "linked_ledger_rows": int(len(linked))})
    return out


def read_documents(input_dir: Path, roles: dict | None, date_format: str = "auto") -> list[dict[str, Any]]:
    """Every invoice / bill file as a normalised frame, with its credit notes set apart."""
    entries = {e["file"]: e for e in (roles or {}).get("files", [])}
    out = []
    for src in discover_sources(Path(input_dir)):
        e = entries.get(src.name)
        if e and e["role"] not in ("TRANSACTIONAL", "NEEDS_REVIEW"):
            continue
        frame, _ = load_source(src)
        if frame is None or frame.empty:
            continue
        cmap = map_columns(frame.columns)
        if not {"doc_id", "doc_date", "amount"} <= set(cmap) or not {"due_date", "terms"} & set(cmap):
            continue
        ids = frame[cmap["doc_id"]].astype(str).str.strip()
        doc_date, _ = parse_dates(frame[cmap["doc_date"]], date_format)
        if "due_date" in cmap:
            due, _ = parse_dates(frame[cmap["due_date"]], date_format)
        else:
            days = parse_money_series(frame[cmap["terms"]].astype(str).str.extract(r"(\d+)")[0])
            due = doc_date + pd.to_timedelta(days.fillna(0), unit="D")

        def text(key: str) -> pd.Series:
            return (frame[cmap[key]].fillna("").astype(str).str.strip() if key in cmap
                    else pd.Series("", index=frame.index))

        signed = parse_money_series(frame[cmap["amount"]])
        net = parse_money_series(frame[cmap["net"]]).abs() if "net" in cmap else signed.abs()
        df = pd.DataFrame({
            "doc_id": ids, "doc_date": doc_date, "due_date": due,
            "amount": signed.abs(), "net": net.fillna(signed.abs()),
            "credit": (signed < 0) | text("doc_type").str.contains("credit note", case=False),
            "against": text("against"), "remarks": text("remarks"),
            "party": text("party"), "party_id": text("party_id"), "doc_type": text("doc_type"),
            "status": text("status"),
            "paid_date_file": (parse_dates(frame[cmap["paid_date"]], date_format)[0] if "paid_date" in cmap
                               else pd.Series(pd.NaT, index=frame.index)),
        })
        df["party"] = df["party"].where(df["party"] != "", df["party_id"])
        bad = df["doc_date"].isna() | df["amount"].isna() | (df["amount"] == 0)
        df["due_date"] = df["due_date"].fillna(df["doc_date"])
        df = df[~bad].reset_index(drop=True)
        credits = _credit_targets(df)
        out.append({"file": src.name, "columns": cmap,
                    "frame": df[~df["credit"]].reset_index(drop=True), "credits": credits,
                    "has_net": "net" in cmap, "rows_dropped": int(bad.sum())})
    return out


def _credit_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Credit notes, each with the document it was set off against: the one whose remarks name the credit note
    (that is where the customer deducted it), else the document it was issued against."""
    c = df[df["credit"]].copy()
    docs = df[~df["credit"]]
    target = []
    for r in c.itertuples():
        named = docs.loc[docs["remarks"].str.contains(r.doc_id, regex=False), "doc_id"]
        target.append(named.iloc[0] if len(named) else r.against if r.against in set(docs["doc_id"]) else "")
    return c.assign(target=target).reset_index(drop=True)


# ===================================================================================== analysis

def _months(start: pd.Timestamp, end: pd.Timestamp) -> pd.PeriodIndex:
    return pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")


def _paid_dates(d: pd.DataFrame, pay: pd.DataFrame) -> dict:
    """doc_id -> date the linked ledger payments first covered the document in full."""
    paid_on = {}
    amounts = d.drop_duplicates("doc_id").set_index("doc_id")["amount"].to_dict()
    for ref, g in pay[pay["reference_id"].isin(amounts)].sort_values("date").groupby("reference_id"):
        amt = float(amounts[ref])
        cum = g["settles"].cumsum()
        hit = g.loc[cum >= amt - TOLERANCE, "date"]
        if len(hit):
            paid_on[ref] = hit.iloc[0]
    return paid_on


def _settled(d: pd.DataFrame, paid_on: dict) -> pd.DataFrame:
    s = d[d["doc_id"].isin(paid_on)].copy()
    s["paid_on"] = s["doc_id"].map(paid_on)
    s["days_to_pay"] = (s["paid_on"] - s["doc_date"]).dt.days
    s["days_late"] = (s["paid_on"] - s["due_date"]).dt.days
    return s


def _stopped_parties(d: pd.DataFrame, pay: pd.DataFrame, cutoff_excl: pd.Timestamp, days: int) -> set:
    """Parties with overdue documents at the cutoff and no payment for `days` days (or, never paid, the oldest
    document `days`+ days past due) - the same rule as the receivables analysis, at any cutoff."""
    p = pay[pay["date"] < cutoff_excl]
    issued = d[d["doc_date"] < cutoff_excl].set_index("doc_id")
    out_amt = (issued["amount"] - p.groupby("reference_id")["settles"].sum().reindex(issued.index, fill_value=0.0))
    today = (cutoff_excl - pd.Timedelta(days=1)).normalize()
    overdue = issued[(out_amt > 0.005) & ((today - issued["due_date"]).dt.days > 0)]
    party_of = d.set_index("doc_id")["party"]
    last = p[p["settles"] > 0].assign(party=lambda x: x["reference_id"].map(party_of)).groupby("party")["date"].max()
    stopped = set()
    for party, g in overdue.groupby("party"):
        lp = last.get(party)
        if lp is None or pd.isna(lp):
            if int((today - g["due_date"]).dt.days.max()) >= days:
                stopped.add(party)
        elif int((today - lp.normalize()).days) >= days:
            stopped.add(party)
    return stopped


def receipt_schedule(d: pd.DataFrame, pay: pd.DataFrame, cutoff_excl: pd.Timestamp, stopped_paying_days: int = 60,
                     max_lag: int = 6) -> dict[str, Any]:
    """Expected cash from receivables, using only what was known before `cutoff_excl`.

    Open documents: each is expected on its issue date + that customer's median days-to-pay (the median over all
    customers when the customer has fewer than 2 paid documents); one already past that date is expected in the
    first month after the cutoff. Customers who have stopped paying are left out (listed as at risk).
    Lag profile, for documents not yet issued: of the amount issued in a month, the share collected 0, 1, ...
    max_lag-1 months later, from documents issued 6-18 months before the cutoff (old enough to have settled)."""
    p = pay[pay["date"] < cutoff_excl]
    settled = _settled(d, _paid_dates(d, p))
    by_party = settled.groupby("party")["days_to_pay"].agg(["median", "size"])
    default_days = float(settled["days_to_pay"].median()) if len(settled) else 30.0
    stopped = _stopped_parties(d, pay, cutoff_excl, stopped_paying_days)
    issued = d[d["doc_date"] < cutoff_excl].copy()
    issued["outstanding"] = (issued["amount"] - issued["doc_id"].map(p.groupby("reference_id")["settles"].sum())
                             .fillna(0.0)).clip(lower=0.0)
    open_docs = issued[issued["outstanding"] > 0.005]
    by_month: dict[str, float] = {}
    at_risk = 0.0
    for _, r in open_docs.iterrows():
        if r["party"] in stopped:
            at_risk += float(r["outstanding"])
            continue
        own = by_party.loc[r["party"]] if r["party"] in by_party.index else None
        days = float(own["median"]) if own is not None and own["size"] >= 2 else default_days
        expected = max(r["doc_date"] + pd.Timedelta(days=round(days)), cutoff_excl)
        m = str(expected.to_period("M"))
        by_month[m] = by_month.get(m, 0.0) + float(r["outstanding"])
    # lag profile from a mature cohort
    cutoff_m = cutoff_excl.to_period("M")
    cohort = d[(d["doc_date"] >= (cutoff_m - 18).to_timestamp()) & (d["doc_date"] < (cutoff_m - 6).to_timestamp())]
    if cohort.empty:
        cohort = d[d["doc_date"] < cutoff_excl]
    c_paid = settled[settled["doc_id"].isin(set(cohort["doc_id"]))]
    lag = ((c_paid["paid_on"].dt.to_period("M") - c_paid["doc_date"].dt.to_period("M"))
           .map(lambda x: x.n)) if len(c_paid) else pd.Series(dtype=int)
    base = float(cohort["amount"].sum())
    profile = [round(float(c_paid.loc[lag == k, "amount"].sum()) / base, 6) if base else 0.0 for k in range(max_lag)]
    return {"cutoff": str(cutoff_excl.date()), "expected_by_month": {k: round(v, 2) for k, v in sorted(by_month.items())},
            "expected_total": round(sum(by_month.values()), 2), "open_documents": int(len(open_docs)),
            "at_risk_stopped_paying": round(at_risk, 2), "stopped_parties": sorted(stopped),
            "default_days_to_pay": round(default_days, 1), "parties_with_own_history": int((by_party["size"] >= 2).sum()),
            "lag_profile": profile,
            "rule": "open documents: issue date + the customer's median days-to-pay (all-customer median with fewer "
                    "than 2 paid documents; past that date -> first month after the cutoff); customers who stopped "
                    "paying excluded. New documents: collected by the historical month-lag profile."}


def payment_behaviour(settled: pd.DataFrame, late_days: float, min_docs: int, stopped: set,
                      last_document: dict | None = None, as_of: pd.Timestamp | None = None) -> dict[str, Any]:
    """Per-customer lateness over every paid document; chronic late payer = median days late above `late_days`
    across at least `min_docs` paid documents. A customer who has also stopped paying is listed on both lists,
    but its money is counted once, under stopped paying (its cash tied up here is 0). Cash tied up (what paying
    on the due date would bring forward) counts only customers still invoiced in the last 90 days."""
    rows = []
    for party, g in settled.groupby("party"):
        med_late = float(g["days_late"].median())
        rows.append({"party": party, "documents_paid": int(len(g)), "median_days_late": round(med_late, 1),
                     "median_days_to_pay": round(float(g["days_to_pay"].median()), 1),
                     "share_paid_late": round(float((g["days_late"] > 0).mean()), 4),
                     "average_monthly_invoiced": round(float(g["amount"].sum())
                                                       / max(g["doc_date"].dt.to_period("M").nunique(), 1), 2),
                     "chronic_late": bool(len(g) >= min_docs and med_late > late_days),
                     "stopped_paying": party in stopped})
    rows.sort(key=lambda r: -r["median_days_late"])
    chronic = [r for r in rows if r["chronic_late"]]
    for r in chronic:
        last = (last_document or {}).get(r["party"])
        r["active"] = bool(as_of is None or (last is not None and (as_of - last).days <= 90))
        # cash that would arrive earlier if the customer paid on the due date: monthly billing x days late / 30;
        # a customer who stopped paying is counted under stopped paying only
        r["cash_tied_up"] = (round(r["average_monthly_invoiced"] * r["median_days_late"] / 30.0, 2)
                             if r["active"] and not r["stopped_paying"] else 0.0)
    return {"by_customer": rows, "chronic_late_payers": chronic,
            "chronic_late_rule": f"median more than {late_days:g} days late across at least {min_docs} paid "
                                 "invoices",
            "also_stopped_paying": [r["party"] for r in chronic if r["stopped_paying"]],
            "cash_tied_up_rule": "average monthly invoicing x median days late / 30, for customers invoiced in the "
                                 "last 90 days (cash that paying on the due date would bring forward)",
            "chronic_cash_tied_up": round(sum(r["cash_tied_up"] for r in chronic), 2)}


def analyse_documents(doc: dict[str, Any], payments: pd.DataFrame, tx: pd.DataFrame, period: tuple[str, str],
                      stopped_paying_days: int = 60, late_payer_days: float = 30,
                      late_payer_min_documents: int = 3) -> dict[str, Any]:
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
    # a credit note settles part of the document it was set off against, without cash
    credits = doc.get("credits")
    credits = credits[credits["doc_date"] < end_excl] if credits is not None else d.iloc[0:0].assign(target="")
    cash_pay = pay
    applied = credits[credits["target"] != ""]
    if len(applied):
        pay = pd.concat([pay, pd.DataFrame({"date": applied["doc_date"], "amount": sign * applied["amount"],
                                            "source": doc["file"], "source_row": 0,
                                            "reference_id": applied["target"], "settles": applied["amount"]})],
                        ignore_index=True)

    def settled_before(cutoff: pd.Timestamp) -> pd.Series:
        return pay[pay["date"] < cutoff].groupby("reference_id")["settles"].sum()

    def outstanding_at(cutoff: pd.Timestamp) -> pd.Series:
        issued = d[d["doc_date"] < cutoff].set_index("doc_id")["amount"]
        paid = settled_before(cutoff).reindex(issued.index, fill_value=0.0)
        return (issued - paid).clip(lower=0.0)

    def overpaid_at(cutoff: pd.Timestamp) -> pd.Series:
        """Paid beyond the document's value (or before it was issued): not a negative receivable / payable."""
        issued = d[d["doc_date"] < cutoff].set_index("doc_id")["amount"]
        paid = settled_before(cutoff)
        return (paid - issued.reindex(paid.index, fill_value=0.0)).clip(lower=0.0)

    over_change = float(overpaid_at(end_excl).sum() - overpaid_at(start).sum())
    opening = outstanding_at(start)
    closing = outstanding_at(end_excl)
    opening_total, closing_total = float(opening.sum()), float(closing.sum())

    # ---- accrual vs cash
    in_period = d[(d["doc_date"] >= start) & (d["doc_date"] < end_excl)]
    linked_in_period = tx[tx["reference_id"].isin(ids)] if "reference_id" in tx else tx.iloc[0:0]
    undocumented = tx[(tx["flow"] == flow) & ~(tx["reference_id"].isin(ids) if "reference_id" in tx else False)]
    cn_period = credits[credits["doc_date"] >= start]
    accrual_documented = float(in_period["amount"].sum() - cn_period["amount"].sum())
    unapplied = float(cn_period.loc[cn_period["target"] == "", "amount"].sum())
    cash_documented = float(sign * linked_in_period["amount"].sum())
    undocumented_total = float(sign * undocumented["amount"].sum())
    wrong_class = linked_in_period[linked_in_period["flow"] != flow]
    accrual_total = accrual_documented + undocumented_total
    cash_total = float(sign * tx.loc[tx["flow"] == flow, "amount"].sum())
    change = closing_total - opening_total

    acc_m = in_period.groupby(in_period["doc_date"].dt.to_period("M"))["amount"].sum().sub(
        cn_period.groupby(cn_period["doc_date"].dt.to_period("M"))["amount"].sum(), fill_value=0.0)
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
    if len(cn_period):
        by_type["Credit notes"] = -float(cn_period["amount"].sum())
    streams = ([{"stream": f"{k} (documents)", "total": round(float(v), 2)} for k, v in by_type.items()]
               + [{"stream": f"{k} (no document; counted when paid)", "total": round(float(v), 2)}
                  for k, v in und_by_cat.items()])

    # revenue by month, stream and party on the accrual basis: documents on their issue date, items with no
    # document when paid (the same split as `streams`); used to trace revenue drops to customers and channels
    lines = []
    if kind == RECEIVABLE:
        doc_lines = in_period.assign(stream=in_period["doc_type"].replace("", "Documented") + " (documents)",
                                     month=in_period["doc_date"].dt.to_period("M").astype(str),
                                     who=in_period["party"].replace("", "Unknown"))
        und = undocumented.assign(
            stream=undocumented["category"].astype(str) + " (no document; counted when paid)",
            month=undocumented["month"].astype(str),
            who=[payer_name(dsc, cp) for dsc, cp in zip(undocumented["description"], undocumented["counterparty"])],
            amount=undocumented["amount"] * sign)
        notes = cn_period.assign(stream="Credit notes (documents)", amount=-cn_period["amount"],
                                 month=cn_period["doc_date"].dt.to_period("M").astype(str), who=cn_period["party"])
        for part in (doc_lines, und, notes):
            for (m, st, who), v in part.groupby(["month", "stream", "who"])["amount"].sum().items():
                lines.append({"month": m, "stream": st, "party": who, "amount": round(float(v), 2)})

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
            "credit_notes": round(float(cn_period["amount"].sum()), 2),
            "change_in_overpaid": round(over_change + unapplied, 2),
            "reconciles": bool(abs(accrual_total - change + over_change + unapplied - cash_total) <= TOLERANCE),
            "reconciliation_gap": round(accrual_total - change + over_change + unapplied - cash_total, 2),
            "linked_rows_in_other_classes": int(len(wrong_class)),
            "explanation": (
                f"{'Accrual revenue' if kind == RECEIVABLE else 'Accrual expenses'} counts documents on their issue "
                "date; cash counts them when paid. The difference is the change in the amount outstanding "
                "between the start and the end of the period. Items with no document count on the same date "
                "under both bases."),
        },
        "streams": streams,
        "monthly": monthly,
        "revenue_lines": lines,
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
    paid_on = _paid_dates(d, pay)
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
    pay_party = cash_pay.assign(party=cash_pay["reference_id"].map(party_of))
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
    over = overpaid_at(end_excl)
    result["overpaid"] = [{"doc_id": i, "party": party_of.get(i, ""), "amount": round(float(v), 2),
                           "payments": int((cash_pay["reference_id"] == i).sum()),
                           "last_payment": str(cash_pay.loc[cash_pay["reference_id"] == i, "date"].max().date())}
                          for i, v in over[over > TOLERANCE].items()]
    def stopped(r: dict) -> bool:
        if r["days_since_last_payment"] is None:      # never paid: only once the oldest bill is long overdue
            return r["oldest_days_past_due"] >= stopped_paying_days
        return r["days_since_last_payment"] >= stopped_paying_days

    result["stopped_paying"] = sorted([r for r in rows if stopped(r)],
                                      key=lambda r: -(r["days_since_last_payment"] or r["oldest_days_past_due"]))
    result["stopped_paying_rule"] = (f"has overdue documents and no payment in the last {stopped_paying_days} days "
                                     f"of the period (a customer who never paid: oldest document {stopped_paying_days}+ "
                                     "days overdue)")

    # ---- payment behaviour and expected receipts (receivables only)
    if kind == RECEIVABLE:
        stopped_set = {r["party"] for r in result["stopped_paying"]}
        result["payment_behaviour"] = payment_behaviour(_settled(d, paid_on), late_payer_days,
                                                        late_payer_min_documents, stopped_set,
                                                        d.groupby("party")["doc_date"].max().to_dict(), end)
        result["receipts_forecast"] = receipt_schedule(d, pay, end_excl, stopped_paying_days)
        # the schedule as it would have been made at the start of each month from the 14th on (rolling-origin
        # backtest of the forecast), keyed by the first month it forecasts
        result["receipts_backtests"] = {
            str(m): {k: v for k, v in receipt_schedule(d, pay, m.to_timestamp(), stopped_paying_days).items()
                     if k in ("cutoff", "expected_by_month", "lag_profile", "at_risk_stopped_paying")}
            for m in months[13:]}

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
                period: tuple[str, str], stopped_paying_days: int = 60, late_payer_days: float = 30,
                late_payer_min_documents: int = 3) -> dict[str, Any]:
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
            out[key] = analyse_documents(best, pay, tx, period, stopped_paying_days, late_payer_days,
                                         late_payer_min_documents)
    return out


__all__ = ["load_documents", "read_documents", "analyse_documents", "analyse_all", "receipt_schedule", "payment_behaviour", "map_columns", "AGEING_BUCKETS",
           "RECEIVABLE", "PAYABLE"]
