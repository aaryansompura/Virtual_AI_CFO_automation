"""Read financial files from the input folder and normalise them into one transaction table.

Supported layouts (detected automatically, per file / per sheet):
  1. Transaction ledger    - one row per transaction: date + amount (or debit/credit, or amount + type)
  2. Wide monthly statement - one row per month, one column per line item (Revenue, Payroll, Rent...)
  3. Transposed statement  - one row per line item, one column per month (typical P&L export)

Output columns: date, description, category_raw, counterparty, amount (signed: + in, - out),
balance, source, source_row, granularity ('transaction' or 'monthly').
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .classification import is_total_line, looks_like_revenue
from .config import PROFILE_FILENAME

DATA_EXTENSIONS = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls"}

ALIASES: dict[str, list[str]] = {
    "date": ["date", "transactiondate", "txndate", "transdate", "postingdate", "posteddate", "postdate",
             "valuedate", "bookingdate", "invoicedate", "paymentdate", "month", "period", "datetime", "day"],
    "description": ["description", "memo", "narration", "narrative", "details", "particulars",
                    "transactiondescription", "transactiondetails", "note", "notes", "item"],
    "category": ["category", "account", "accountname", "glaccount", "ledger", "ledgeraccount", "class",
                 "expensecategory", "expensetype", "costcenter", "lineitem", "head", "accounthead", "ledgerhead"],
    "sub_category": ["subcategory", "subcat", "subaccount", "subclass", "detailtype", "subhead", "subledger"],
    "account_code": ["accountcode", "glcode", "accountno", "accountnumber", "glaccountcode", "nominalcode",
                     "acctcode", "coacode", "ledgercode"],
    "reference_id": ["referenceid", "reference", "ref", "refno", "referenceno", "referencenumber", "invoiceid",
                     "invoiceno", "invoicenumber", "billid", "billno", "documentid", "docid", "documentno",
                     "chqrefno", "chequerefno", "chqno", "chequeno"],
    "payment_method": ["paymentmethod", "paymentmode", "method", "mode", "channel", "paymentchannel",
                       "salechannel", "saleschannel"],
    "counterparty": ["vendor", "payee", "merchant", "customer", "client", "counterparty", "supplier",
                     "name", "payer", "company"],
    "amount": ["amount", "value", "transactionamount", "netamount", "amt", "sum", "total", "amountusd",
               "amounteur", "amountgbp", "amountinr", "localamount"],
    "debit": ["debit", "debits", "withdrawal", "withdrawals", "moneyout", "paidout", "outflow", "outflows",
              "debitamount", "spent", "payments", "out"],
    "credit": ["credit", "credits", "deposit", "deposits", "moneyin", "paidin", "inflow", "inflows",
               "creditamount", "received", "receipts", "in"],
    "type": ["type", "transactiontype", "txntype", "drcr", "debitcredit", "direction", "flow", "kind",
             "entrytype"],
    "balance": ["balance", "runningbalance", "closingbalance", "availablebalance", "ledgerbalance",
                "cashbalance", "endingbalance"],
}
_ALIAS_LOOKUP = {alias: canon for canon, aliases in ALIASES.items() for alias in aliases}

OUT_TYPES = {"debit", "dr", "d", "expense", "expenses", "withdrawal", "payment", "out", "outflow", "spend",
             "purchase", "charge", "fee", "bill", "cost", "outgoing", "paid"}
IN_TYPES = {"credit", "cr", "c", "income", "revenue", "deposit", "in", "inflow", "sale", "sales", "receipt",
            "received", "refund", "incoming", "payout"}

TRANSACTION_COLUMNS = ["date", "description", "category_raw", "sub_category", "account_code", "counterparty",
                       "reference_id", "payment_method", "amount", "balance",
                       "source", "source_row", "granularity", "sign_mode"]


class LoaderError(Exception):
    """A file could not be read or understood."""


@dataclass
class LoadIssue:
    level: str      # "error" | "warning" | "info"
    source: str
    message: str


@dataclass
class LoadResult:
    frames: list[pd.DataFrame] = field(default_factory=list)
    issues: list[LoadIssue] = field(default_factory=list)
    files_read: list[str] = field(default_factory=list)
    layouts: dict[str, str] = field(default_factory=dict)
    files_excluded: dict[str, str] = field(default_factory=dict)   # file -> reason (from data roles)


# --------------------------------------------------------------------------- parsing primitives

def norm(s: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


_NUM_CLEAN = re.compile(r"[^\d.\-]")


def parse_amount(value: object) -> float:
    """Parse '$1,234.50', '(500)', '1,234.50 CR', '250 DR', '-75', '12.5-' into a float (NaN if impossible)."""
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return float(value)
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null", "-", "--", "n/a", "na"}:
        return np.nan
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1]
    low = s.lower()
    if low.endswith("dr"):
        negative, s = True, s[:-2]
    elif low.endswith("cr"):
        s = s[:-2]
    s = s.strip()
    if s.endswith("-"):
        negative, s = True, s[:-1]
    cleaned = _NUM_CLEAN.sub("", s)
    if cleaned.count("-") > 1 or cleaned in {"", "-", ".", "-."}:
        return np.nan
    if "-" in cleaned and not cleaned.startswith("-"):
        return np.nan
    try:
        num = float(cleaned)
    except ValueError:
        return np.nan
    return -abs(num) if negative else num


def parse_dates(values: pd.Series, preference: str = "auto") -> tuple[pd.Series, str]:
    """Parse a column of dates. Tries month-first and day-first and keeps the reading with fewer failures.

    Excel serial numbers (e.g. 45292) are converted too. Returns (parsed, method)."""
    s = values.copy()
    numeric = pd.to_numeric(s, errors="coerce")
    serial_mask = numeric.between(20000, 80000) & ~s.astype(str).str.contains(r"[-/.]", regex=True)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if serial_mask.any():
        out[serial_mask] = pd.to_datetime(numeric[serial_mask], unit="D", origin="1899-12-30")
    rest = s[~serial_mask]
    if rest.empty:
        return out, "excel-serial"
    if pd.api.types.is_datetime64_any_dtype(rest):
        out[~serial_mask] = pd.to_datetime(rest, errors="coerce")
        return out, "native"
    text = rest.astype(str).str.strip()
    mf = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=False)
    df = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=True)
    method = "month-first"
    best = mf
    # For a/b/yyyy dates, a first part above 12 proves day-first; a second part above 12 proves month-first.
    parts = text.str.extract(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})\b").astype(float)
    if preference in ("day-first", "month-first"):
        best, method = (df, "day-first") if preference == "day-first" else (mf, "month-first")
    elif parts.notna().all(axis=1).mean() > 0.5:
        first_big, second_big = (parts[0] > 12).any(), (parts[1] > 12).any()
        if first_big and not second_big:
            best, method = df, "day-first"
        elif not first_big and not second_big and (parts[0] != parts[1]).any():
            method = "ambiguous-month-first"
    elif df.notna().sum() > mf.notna().sum():
        best, method = df, "day-first"
    out[~serial_mask] = best
    return out, method


_MONTH_FORMATS = ["%b %Y", "%B %Y", "%Y-%m", "%b-%y", "%b-%Y", "%B-%y", "%B-%Y", "%m/%Y", "%m-%Y",
                  "%Y-%m-%d", "%b %y", "%Y/%m", "%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d %H:%M:%S"]


def parse_month_label(value: object) -> pd.Timestamp | None:
    """Parse a column header such as 'Jan 2025', '2025-01', 'Jan-25' into the first day of that month."""
    if isinstance(value, (pd.Timestamp,)) or hasattr(value, "year") and hasattr(value, "month"):
        try:
            return pd.Timestamp(year=value.year, month=value.month, day=1)
        except Exception:  # noqa: BLE001
            return None
    s = str(value).strip()
    if not s or len(s) > 30 or not re.search(r"\d", s):
        return None
    for fmt in _MONTH_FORMATS:
        try:
            ts = pd.to_datetime(s, format=fmt)
            return pd.Timestamp(year=ts.year, month=ts.month, day=1)
        except (ValueError, TypeError):
            continue
    return None


# --------------------------------------------------------------------------- file reading

def discover_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise LoaderError(f"Input folder not found: {input_dir}")
    files = sorted(p for p in input_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in DATA_EXTENSIONS
                   and p.name != PROFILE_FILENAME and not p.name.startswith(("~$", ".")))
    return files


def _read_text_grid(path: Path) -> list[list[str]]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    sample = "\n".join(lines[len(lines) // 4: len(lines) // 4 + 50] or lines[:50])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delim = dialect.delimiter
    except csv.Error:
        delim = "\t" if path.suffix.lower() == ".tsv" else ","
    return [row for row in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)]


def read_grids(path: Path) -> list[tuple[str, pd.DataFrame]]:
    """Return [(label, raw_grid_dataframe)] with no header applied; one per sheet for Excel."""
    ext = path.suffix.lower()
    if ext in {".csv", ".tsv", ".txt"}:
        rows = _read_text_grid(path)
        if not rows:
            return []
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]
        return [(path.name, pd.DataFrame(rows, dtype=object))]
    try:
        sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
    except ImportError as exc:
        engine = "xlrd" if ext == ".xls" else "openpyxl"
        raise LoaderError(f"Reading {path.name} needs the '{engine}' package: pip install {engine}") from exc
    except Exception as exc:  # noqa: BLE001
        raise LoaderError(f"Could not open {path.name}: {exc}") from exc
    return [(f"{path.name}[{name}]", grid.dropna(how="all").dropna(axis=1, how="all"))
            for name, grid in sheets.items() if not grid.dropna(how="all").empty]


# --------------------------------------------------------------------------- layout detection

def map_columns(headers: list[object]) -> dict[str, int]:
    """Map canonical field -> column index. Exact alias matches first, then prefix matches."""
    mapping: dict[str, int] = {}
    normed = [norm(h) for h in headers]
    for i, h in enumerate(normed):
        canon = _ALIAS_LOOKUP.get(h)
        if canon and canon not in mapping:
            mapping[canon] = i
    used = set(mapping.values())
    for i, h in enumerate(normed):
        if i in used or not h:
            continue
        for canon, aliases in ALIASES.items():
            if canon in mapping or (h.endswith("date") and canon != "date"):   # "Value Date" is not an amount
                continue
            if any(h.startswith(a) and len(a) >= 4 for a in aliases):
                mapping[canon] = i
                used.add(i)
                break
    return mapping


def find_header_row(grid: pd.DataFrame, max_scan: int = 25) -> int | None:
    for i in range(min(max_scan, len(grid))):
        cells = [norm(c) for c in grid.iloc[i].tolist() if not pd.isna(c) and str(c).strip()]
        hits = {_ALIAS_LOOKUP[c] for c in cells if c in _ALIAS_LOOKUP}
        # A header row names a date column plus at least one other column (ledger or wide statement).
        if "date" in hits and len(cells) >= 2:
            return i
    return None


def find_month_header_row(grid: pd.DataFrame, max_scan: int = 25) -> int | None:
    for i in range(min(max_scan, len(grid))):
        months = [parse_month_label(c) for c in grid.iloc[i].tolist()[1:] if not pd.isna(c)]
        if sum(m is not None for m in months) >= 2:
            return i
    return None


# --------------------------------------------------------------------------- layout builders

def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=TRANSACTION_COLUMNS)


def _sign_from_type(t: object) -> int:
    v = norm(t)
    if v in OUT_TYPES:
        return -1
    if v in IN_TYPES:
        return 1
    return 0


def build_ledger(grid: pd.DataFrame, header_row: int, label: str, issues: list[LoadIssue]) -> pd.DataFrame:
    headers = grid.iloc[header_row].tolist()
    body = grid.iloc[header_row + 1:].reset_index(drop=True)
    cmap = map_columns(headers)

    def col(name: str) -> pd.Series:
        if name in cmap:
            return body.iloc[:, cmap[name]]
        return pd.Series([None] * len(body), dtype=object)

    has_amount = "amount" in cmap
    has_dc = "debit" in cmap or "credit" in cmap
    if not has_amount and not has_dc:
        return build_wide(grid, header_row, cmap, label, issues)

    if has_dc and not has_amount:
        debit = col("debit").map(parse_amount).fillna(0).abs()
        credit = col("credit").map(parse_amount).fillna(0).abs()
        both_missing = col("debit").map(parse_amount).isna() & col("credit").map(parse_amount).isna()
        amount = credit - debit
        amount[both_missing] = np.nan
        sign_note = "debit/credit columns (credit = money in, debit = money out)"
        sign_mode = "debit_credit"
    else:
        amount = col("amount").map(parse_amount)
        sign_note = "signed amount column"
        sign_mode = "signed"
        if "type" in cmap:
            signs = col("type").map(_sign_from_type)
            known = signs != 0
            amount = amount.where(~known, amount.abs() * signs)
            sign_note = f"amount + type column ({int(known.sum())} rows signed by type)"
            sign_mode = "type"

    desc = col("description").fillna("").astype(str).str.strip()
    cparty = col("counterparty").fillna("").astype(str).str.strip()
    desc = desc.where(desc != "", cparty)

    out = pd.DataFrame({
        "date_raw": col("date"),
        "description": desc,
        "category_raw": col("category").fillna("").astype(str).str.strip(),
        "sub_category": col("sub_category").fillna("").astype(str).str.strip(),
        "account_code": col("account_code").fillna("").astype(str).str.strip(),
        "counterparty": cparty,
        "reference_id": col("reference_id").fillna("").astype(str).str.strip(),
        "payment_method": col("payment_method").fillna("").astype(str).str.strip(),
        "amount": amount.astype(float),
        "balance": col("balance").map(parse_amount) if "balance" in cmap else np.nan,
        "source": label,
        "source_row": body.index + header_row + 2,   # 1-based row number in the original file
        "granularity": "transaction",
        "sign_mode": sign_mode,
    })
    issues.append(LoadIssue("info", label, f"Transaction ledger; columns mapped: "
                            + ", ".join(f"{k}<-'{headers[v]}'" for k, v in cmap.items())
                            + f"; sign convention: {sign_note}."))
    return out


def build_wide(grid: pd.DataFrame, header_row: int, cmap: dict[str, int], label: str,
               issues: list[LoadIssue]) -> pd.DataFrame:
    """Rows are months, columns are line items."""
    headers = grid.iloc[header_row].tolist()
    body = grid.iloc[header_row + 1:].reset_index(drop=True)
    date_idx = cmap["date"]
    records = []
    used_cols, skipped = [], []
    for j, h in enumerate(headers):
        if j == date_idx or pd.isna(h) or str(h).strip() == "":
            continue
        values = body.iloc[:, j].map(parse_amount)
        if values.notna().mean() < 0.5:
            continue
        name = str(h).strip()
        if is_total_line(name):
            skipped.append(name)
            continue
        used_cols.append(name)
        revenue = looks_like_revenue(name)
        for i, v in values.items():
            if pd.isna(v) or v == 0:
                continue
            records.append({"date_raw": body.iloc[i, date_idx], "description": name, "category_raw": name,
                            "sub_category": "", "account_code": "", "counterparty": "", "reference_id": "", "payment_method": "", "amount": float(v) if revenue else -abs(float(v)),
                            "balance": np.nan, "source": label, "source_row": i + header_row + 2,
                            "granularity": "monthly", "sign_mode": "statement"})
    if not used_cols:
        raise LoaderError(f"{label}: found a date column but no amount, debit/credit or numeric line-item columns")
    issues.append(LoadIssue("info", label, f"Wide monthly statement; line items used: {', '.join(used_cols)}"
                            + (f"; skipped derived total columns: {', '.join(skipped)}" if skipped else "")
                            + ". Revenue-like items treated as inflows, all others as expenses."))
    return pd.DataFrame(records) if records else _empty()


def build_transposed(grid: pd.DataFrame, header_row: int, label: str, issues: list[LoadIssue]) -> pd.DataFrame:
    """Rows are line items, columns are months (typical P&L export)."""
    header = grid.iloc[header_row].tolist()
    month_cols = {j: parse_month_label(h) for j, h in enumerate(header) if j > 0 and not pd.isna(h)}
    month_cols = {j: m for j, m in month_cols.items() if m is not None}
    section = None
    records, used, skipped = [], [], []
    for i in range(header_row + 1, len(grid)):
        row = grid.iloc[i].tolist()
        name = str(row[0]).strip() if not pd.isna(row[0]) else ""
        if not name:
            continue
        values = {j: parse_amount(row[j]) for j in month_cols if j < len(row)}
        numeric = {j: v for j, v in values.items() if not pd.isna(v)}
        low = name.lower()
        if not numeric:   # section header row
            if re.search(r"revenue|income|sales", low) and not re.search(r"expense|cost", low):
                section = "revenue"
            elif re.search(r"expense|cost|operating|overhead|spend", low):
                section = "expense"
            continue
        if is_total_line(name):
            skipped.append(name)
            continue
        is_rev = looks_like_revenue(name) or (section == "revenue" and not re.search(r"cost|expense", low))
        used.append(name)
        for j, v in numeric.items():
            if v == 0:
                continue
            records.append({"date_raw": month_cols[j], "description": name, "category_raw": name,
                            "sub_category": "", "account_code": "", "counterparty": "", "reference_id": "", "payment_method": "", "amount": float(v) if is_rev else -abs(float(v)),
                            "balance": np.nan, "source": label, "source_row": i + 1, "granularity": "monthly", "sign_mode": "statement"})
    if not used:
        raise LoaderError(f"{label}: month columns found but no numeric line items")
    issues.append(LoadIssue("info", label, f"Transposed statement ({len(month_cols)} month columns); "
                            f"line items used: {', '.join(used)}"
                            + (f"; skipped derived totals: {', '.join(skipped)}" if skipped else "") + "."))
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- entry point

def load_input(input_dir: Path, roles: dict | None = None) -> LoadResult:
    """Read every financial file into transaction frames.

    roles: the file_roles document from vcfo.data_roles. When given, only the files it selects are read,
    so summaries of money that is already in a ledger (and second ledgers of the same money) are not
    added on top of it. Without it every file is read, as before."""
    result = LoadResult()
    files = discover_files(input_dir)
    if not files:
        raise LoaderError(f"No financial files found in '{input_dir}'. Supported: "
                          + ", ".join(sorted(DATA_EXTENSIONS)))
    selection = None
    if roles is not None:
        from .data_roles import select_money_sources
        selection = select_money_sources(roles)
        for msg in selection["warnings"]:
            result.issues.append(LoadIssue("warning", "file roles", msg))
    for path in files:
        if selection is not None:
            labels = [path.name] + [n for n in selection["excluded"] if n.startswith(path.name + "[")]
            reason = next((selection["excluded"][n] for n in labels if n in selection["excluded"]), None)
            if reason and not any(n in selection["use"] for n in labels):
                result.files_excluded[path.name] = reason
                result.issues.append(LoadIssue("info", path.name, f"Not added to the money table: {reason}."))
                continue
        try:
            grids = read_grids(path)
        except LoaderError as exc:
            result.issues.append(LoadIssue("error", path.name, str(exc)))
            continue
        if not grids:
            result.issues.append(LoadIssue("warning", path.name, "File is empty - skipped."))
            continue
        for label, grid in grids:
            if selection is not None and label in selection["excluded"]:
                result.files_excluded[label] = selection["excluded"][label]
                result.issues.append(LoadIssue("info", label,
                                               f"Not added to the money table: {selection['excluded'][label]}."))
                continue
            try:
                hdr = find_header_row(grid)
                if hdr is not None:
                    frame = build_ledger(grid, hdr, label, result.issues)
                    layout = "monthly statement (wide)" if (not frame.empty and
                                                            frame["granularity"].iloc[0] == "monthly") else "ledger"
                else:
                    mhdr = find_month_header_row(grid)
                    if mhdr is None:
                        raise LoaderError(f"{label}: could not find a date column or month headers - skipped. "
                                          "Expected a header row with e.g. 'Date' and 'Amount'.")
                    frame = build_transposed(grid, mhdr, label, result.issues)
                    layout = "monthly statement (transposed)"
            except LoaderError as exc:
                result.issues.append(LoadIssue("error", label, str(exc)))
                continue
            if frame.empty:
                result.issues.append(LoadIssue("warning", label, "No usable rows found."))
                continue
            result.frames.append(frame)
            result.layouts[label] = layout
        result.files_read.append(path.name)
    return result
