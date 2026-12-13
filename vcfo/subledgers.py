"""Supporting files that describe the same business as the cash ledger, recognised by their columns (never by file
name), and the links between ledger rows and those files.

Kinds: orders (online / counter sales), settlements (marketplace or processor payouts with fees), employees (pay
master), loan (instalment schedule), stock (periodic closing stock at cost). Invoices and bills are read by
vcfo/documents.py; period summaries (MIS) are checked by vcfo/reconciliation.py.

A ledger row is linked to a document in one of two ways:
  id       the document's ID occurs in the row's reference or narration as a whole word;
  amount   the row names the document's party and its amount equals one open document of that party exactly. A
           short name in the narration counts as the party's when rows linked by ID show who it belongs to.
A link is evidence about which document the money settles. It never uses a description to guess a category; an
unlabelled row that is linked takes the label the other rows linked to the same file carry.

Nothing here is added to the money table. All arithmetic is in Python."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd

from .data_roles import discover_sources, load_source, parse_money_series
from .loader import parse_dates

ORDERS, SETTLEMENTS, EMPLOYEES, LOAN, STOCK = "orders", "settlements", "employees", "loan", "stock"
NAME_MATCH = 0.75            # share of the party's name found in the narration for an amount link
REVERSAL_DAYS = 30           # an opposite entry of the same amount and party within this many days is a reversal

FIELDS: dict[str, dict[str, str]] = {          # kind -> field -> regex on the normalised header
    SETTLEMENTS: {"id": r"(settlement|payout)(id|no|ref\w*)", "net": r"net(payout|settlement|amount|paid)|payoutamount",
                  "gross": r"gross\w*", "date": r"(payout|settlement|payment|paid)date",
                  "start": r"(week|period|cycle)?(start|from)(date)?", "end": r"(week|period|cycle)?(end|to)(date)?",
                  "returns": r"(returns?|refunds?)(?!date)\w*", "orders": r"orders|ordercount|units"},
    ORDERS: {"id": r"order(id|no|number|ref)", "date": r"order(date|edon|dt)|date",
             "amount": r"(order)?(amount|value|total)\w*", "status": r"(order)?status|state",
             "refund_date": r"(refund|return)\w*(date|on)"},
    EMPLOYEES: {"id": r"(emp|employee|staff)(id|no|code)", "pay": r"monthly(ctc|salary|pay|gross)|salary|ctc",
                "join": r"(join|joining|hire|start)\w*", "exit": r"(exit|leaving|termination|end|relieving)\w*"},
    LOAN: {"date": r"(due|emi|payment|instal\w*)date", "emi": r"emi|instal\w*(amount)?|payment",
           "interest": r"interest\w*", "principal": r"principal\w*",
           "closing": r"(closing|outstanding|balance)\w*"},
    STOCK: {"date": r"(month|period)(end)?|date|asof\w*", "stock": r"(closing|ending)?(stock|inventory)(?!count)\w*"},
}
REQUIRED = {SETTLEMENTS: ("id", "net", "gross", "date"), ORDERS: ("id", "date", "amount", "status"),
            EMPLOYEES: ("id", "pay"), LOAN: ("date", "emi", "interest", "principal"), STOCK: ("date", "stock")}
DATE_FIELDS = {"date", "start", "end", "refund_date", "join", "exit"}
USED_FOR = {ORDERS: "online / counter sales on the order date, returns and gateway charges",
            SETTLEMENTS: "marketplace sales, fees and payout checks",
            EMPLOYEES: "payroll checks (leavers, pay above the master)",
            LOAN: "loan instalments due, interest split and the cash forecast",
            STOCK: "cost of goods sold and stock cover"}


def _norm(h: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(h).lower())


def _map(columns, fields: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for field, rx in fields.items():
        hit = next((c for c in columns if c not in out.values() and re.fullmatch(rx, _norm(c))), None)
        if hit is not None:
            out[field] = hit
    return out


def detect(columns) -> tuple[str, dict[str, str]] | None:
    """(kind, field -> column) of a supporting file, or None. Files with a due date or payment terms and a
    document ID are invoices / bills and are left to vcfo/documents.py."""
    for kind, fields in FIELDS.items():
        cmap = _map(columns, fields)
        if set(REQUIRED[kind]) <= set(cmap):
            if kind == ORDERS and any(re.fullmatch(r"due(date|on)|terms\w*", _norm(c)) for c in columns):
                continue
            if kind == STOCK and len(columns) > 5:          # a wide summary that happens to hold a stock line
                continue
            return kind, cmap
    return None


def _read(raw: pd.DataFrame, kind: str, cmap: dict[str, str], date_format: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normalised frame and facts about the file (fee columns, whether amounts include sales tax)."""
    info: dict[str, Any] = {}
    f = pd.DataFrame(index=raw.index)
    for field, col in cmap.items():
        if field in DATE_FIELDS:
            f[field] = parse_dates(raw[col], date_format)[0]
        elif field in ("id", "status"):
            f[field] = raw[col].fillna("").astype(str).str.strip()
        else:
            f[field] = parse_money_series(raw[col])
    if kind == SETTLEMENTS:         # every other money column: tax-like ones are recoverable, the rest are fees
        fees, taxes = [], []
        for c in raw.columns:
            if c in cmap.values() or parse_money_series(raw[c]).isna().any() or re.search(r"(id|no|count)$", _norm(c)):
                continue
            (taxes if re.search(r"gst|vat|tax|tcs|tds", _norm(c)) else fees).append(c)
        f["fees"] = sum((parse_money_series(raw[c]).abs() for c in fees), pd.Series(0.0, index=raw.index))
        f["recoverable_tax"] = sum((parse_money_series(raw[c]).abs() for c in taxes), pd.Series(0.0, index=raw.index))
        f["returns"] = f["returns"].abs() if "returns" in f else 0.0
        info = {"fee_columns": fees, "tax_columns": taxes}
    if kind in (ORDERS, SETTLEMENTS):
        col = _norm(cmap["amount" if kind == ORDERS else "gross"])
        info["tax_inclusive"] = bool("incl" in col and re.search(r"gst|vat|tax", col))
    if kind == ORDERS:
        st = f["status"].str.lower()
        f["cancelled"] = st.str.contains("cancel|void|reject")
        f["sale"] = ~f["cancelled"] & ~st.str.contains("return|refund|rto")
    return f.dropna(subset=[x for x in REQUIRED[kind] if x not in ("id", "status")]).reset_index(drop=True), info


def load_subledgers(input_dir: Path, exclude: set[str], date_format: str = "auto") -> dict[str, dict[str, Any]]:
    """kind -> {file, columns, frame, info} for each supporting file not already used as a cash ledger (`exclude`).
    With several files of one kind their rows are stacked."""
    out: dict[str, dict[str, Any]] = {}
    for src in discover_sources(Path(input_dir)):
        if src.name in exclude:
            continue
        raw, _ = load_source(src)
        hit = detect(raw.columns) if raw is not None and not raw.empty else None
        if not hit:
            continue
        kind, cmap = hit
        f, info = _read(raw, kind, cmap, date_format)
        if f.empty:
            continue
        if kind in out:
            out[kind]["frame"] = pd.concat([out[kind]["frame"], f], ignore_index=True)
            out[kind]["file"] += f", {src.name}"
        else:
            out[kind] = {"file": src.name, "columns": cmap, "frame": f, "info": info}
    return out


# ================================================================ links

def _squash(s: str) -> str:
    s = re.sub(r"\b(pvt|private|ltd|limited|llp|inc|llc|co|company|and)\b", " ", str(s).lower().replace("&", " and "))
    return re.sub(r"[^a-z]", "", s)


def name_score(party: str, text: str) -> float:
    """Share of the party's name that appears, in order and in runs of 3+ letters, in the narration."""
    p, t = _squash(party), _squash(text)
    if len(p) < 4:
        return 0.0
    blocks = SequenceMatcher(None, p, t, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size >= 3) / len(p)


def _alias(text: str, ids: re.Pattern) -> str:
    """The payer as the bank writes it: the narration without document IDs, numbers and payment-rail words."""
    t = re.sub(r"\S*\d\S*", " ", re.sub(r"[/|:_]+", " ", ids.sub(" ", str(text))))
    return re.sub(r"[^a-z]", "", re.sub(r"\b(neft|rtgs|imps|upi|ach|chq|dep|cr|dr)\b", " ", t.lower()))


def _linkable(doc_id: str) -> bool:
    return len(doc_id) >= 4 and any(c.isdigit() for c in doc_id) and any(c.isalpha() for c in doc_id)


def link_ledger(ledger: pd.DataFrame, docs: list[dict[str, Any]], subs: dict[str, dict[str, Any]],
                date_format: str = "auto", reversal_days: int = REVERSAL_DAYS) -> pd.DataFrame:
    """Set reference_id / counterparty / linked_file / link_method on ledger rows that settle a known document.

    docs: [{file, frame (doc_id, party, amount, doc_date, due_date), credits}] from documents.read_documents."""
    df = ledger.copy()
    for c in ("linked_file", "link_method"):
        df[c] = ""
    owner: dict[str, tuple[str, str]] = {}
    for d in docs:
        owner.update({i: (d["file"], p) for i, p in zip(d["frame"]["doc_id"], d["frame"]["party"])})
    for kind in (SETTLEMENTS, EMPLOYEES):
        if kind in subs:
            owner.update({i: (subs[kind]["file"], i if kind == EMPLOYEES else "") for i in subs[kind]["frame"]["id"]})
    ids = sorted((i for i in owner if _linkable(i)), key=len, reverse=True)
    if not ids:
        return df
    rx = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, ids)) + r")(?![A-Za-z0-9])", re.I)
    canon = {i.lower(): i for i in ids}

    def put(idx, doc_id: str, method: str) -> None:
        file, party = owner[doc_id]
        df.at[idx, "reference_id"] = doc_id
        df.at[idx, "linked_file"], df.at[idx, "link_method"] = file, method
        if party and not str(df.at[idx, "counterparty"] or "").strip():
            df.at[idx, "counterparty"] = party

    for idx, ref, text in zip(df.index, df["reference_id"], df["description"]):
        hits = {canon[h.lower()] for s in (ref, text) for h in rx.findall(str(s or ""))}
        if len(hits) == 1:
            put(idx, hits.pop(), "id")
    dates = parse_dates(df["date_raw"], date_format)[0]
    for d in docs:
        _link_by_amount(df, d, dates, put, rx, reversal_days)
    return df


def _link_by_amount(df: pd.DataFrame, d: dict[str, Any], dates: pd.Series, put, rx: re.Pattern,
                    reversal_days: int = REVERSAL_DAYS) -> None:
    """Rows naming a party with exactly the amount of one of its open documents (the one due first when several
    are equal), and reversals of such payments (a bounced cheque)."""
    info = d["frame"].drop_duplicates("doc_id").set_index("doc_id")
    linked = df[df["linked_file"] == d["file"]]
    if linked.empty or not (info["party"] != "").any():
        return
    sign = 1 if linked["amount"].sum() > 0 else -1
    credit = d["credits"].groupby("target")["amount"].sum()
    paid = (linked["amount"] * sign).groupby(linked["reference_id"]).sum()
    due = info["amount"] - credit.reindex(info.index, fill_value=0.0) - paid.reindex(info.index, fill_value=0.0)
    settled = {i: df.at[i, "reference_id"] for i in linked.index}
    owners: dict[str, set] = {}                 # name as the bank writes it -> parties it was seen with
    for i, ref in settled.items():
        owners.setdefault(_alias(df.at[i, "description"], rx), set()).add(info.at[ref, "party"])

    def is_party(party: str, text: str) -> float:
        known = owners.get(_alias(text, rx), set())
        return 1.0 if known == {party} else name_score(party, text)

    todo = [i for i in df.index[(df["linked_file"] == "") & df["amount"].notna()] if pd.notna(dates[i])]
    for idx in sorted(todo, key=lambda i: (dates[i], i)):
        amt, when, text = float(df.at[idx, "amount"]) * sign, dates[idx], df.at[idx, "description"]
        if amt > 0:
            # a payment that is reversed soon after settles nothing: link the pair to the document it was meant for
            bounced = any(abs(float(df.at[j, "amount"]) * sign + amt) <= 1.0
                          and pd.Timedelta(0) <= dates[j] - when <= pd.Timedelta(days=reversal_days) for j in todo)
            same = (due - amt).abs() <= 1.0
            if bounced:
                same |= (info["amount"] - amt).abs() <= 1.0
            cands = [(is_party(info.at[i, "party"], text), i) for i in due.index[same]
                     if info.at[i, "doc_date"] <= when]
            cands = [c for c in cands if c[0] >= NAME_MATCH]
            if not cands:
                continue
            best = max(c[0] for c in cands)
            doc_id = min((i for s, i in cands if s == best), key=lambda i: info.at[i, "due_date"])
            put(idx, doc_id, "amount and party")
            settled[idx] = doc_id
        else:
            prior = [i for i, ref in settled.items() if abs(float(df.at[i, "amount"]) * sign + amt) <= 1.0
                     and pd.Timedelta(0) <= when - dates[i] <= pd.Timedelta(days=reversal_days)
                     and is_party(info.at[ref, "party"], text) >= NAME_MATCH]
            if not prior:
                continue
            doc_id = settled[prior[-1]]
            put(idx, doc_id, "reversal")
        due[doc_id] -= amt


def label_linked(tx: pd.DataFrame) -> int:
    """An unlabelled row linked to a file takes the category and class most rows linked to that file (moving the
    same way) carry. Returns the number of rows labelled."""
    n = 0
    missing = tx["classified_by"] == "direction-fallback"
    for _, g in tx[tx["linked_file"] != ""].groupby(["linked_file", tx["amount"] > 0]):
        known, todo = g[~missing[g.index]], g.index[missing[g.index]]
        if known.empty or not len(todo):
            continue
        cat, std, flow = known.groupby(["category", "std_category", "flow"]).size().idxmax()
        for col, v in (("category", cat), ("std_category", std), ("flow", flow), ("classified_by", "linked document")):
            tx.loc[todo, col] = v
        n += len(todo)
    return n


LABEL_COLUMNS = ["category", "std_category", "flow"]
PATTERN = "narration pattern"


def narration_key(text: Any) -> str:
    """The narration without numbers, references and dates: what rows of the same kind have in common."""
    return " ".join(re.sub(r"[^a-z ]", " ", re.sub(r"\S*\d\S*", " ", str(text).lower())).split())


def _pattern_labels(tx: pd.DataFrame) -> list[dict[str, Any]]:
    """For each row with no label: the label most rows with the same narration pattern and the same direction carry.
    Only rows labelled by their own category count as evidence."""
    keys = tx["description"].map(narration_key)
    missing = tx["classified_by"] == "direction-fallback"
    evidence = ~missing & ~tx["classified_by"].isin(["linked document", PATTERN])
    known = {k: g.value_counts() for k, g in
             tx[evidence & (keys != "")].groupby([keys, tx["amount"] > 0])[LABEL_COLUMNS]}
    out = []
    for idx in tx.index[missing]:
        n = known.get((keys[idx], tx.at[idx, "amount"] > 0))
        if n is None:
            continue
        r, label = tx.loc[idx], n.index[0]
        out.append({"index": idx, "label": label, "date": str(r["date"].date()), "description": r["description"],
                    "amount": round(float(r["amount"]), 2), "source": f"{r['source']} row {r['source_row']}",
                    "pattern": keys[idx], "current_class": r["flow"], "suggested_category": label[0],
                    "suggested_class": label[2], "same_label_rows": int(n.iloc[0]),
                    "same_narration_rows": int(n.sum())})
    return out


def apply_pattern_labels(tx: pd.DataFrame, min_share: float, min_count: int) -> list[dict[str, Any]]:
    """Give rows with no label the one their narration pattern consistently carries, when at least min_count rows and
    min_share of them agree. Changes tx in place and returns what was applied, with the evidence."""
    if not min_count:
        return []
    done = []
    for h in _pattern_labels(tx):
        if h["same_label_rows"] < min_count or h["same_label_rows"] < min_share * h["same_narration_rows"]:
            continue
        idx, label = h.pop("index"), h.pop("label")
        for col, v in zip(LABEL_COLUMNS, label):
            tx.loc[idx, col] = v
        tx.loc[idx, "classified_by"] = PATTERN
        done.append({**h, "evidence": f"{h['same_label_rows']} of {h['same_narration_rows']} rows"})
    return done


def label_suggestions(tx: pd.DataFrame) -> list[dict[str, Any]]:
    """Labels for rows still without one, below the thresholds for applying them: listed for a person to confirm."""
    return [{k: v for k, v in h.items() if k not in ("index", "label")} for h in _pattern_labels(tx)]


__all__ = ["ORDERS", "SETTLEMENTS", "EMPLOYEES", "LOAN", "STOCK", "USED_FOR", "detect", "load_subledgers",
           "link_ledger", "label_linked", "label_suggestions", "apply_pattern_labels", "name_score"]
