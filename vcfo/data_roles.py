"""Give every input file exactly one data role before any analysis runs.

Roles
  TRANSACTIONAL  one row per real event (transactions, invoices, bills, payments, orders)
  AGGREGATE      pre-computed summaries (monthly totals, cash summaries, P&L tables)
  MASTER         reference / context data (company profile, customer list, chart of accounts, settings)
  BALANCE        point-in-time balances (bank statements, opening / closing balance tables)
  NEEDS_REVIEW   the evidence does not reach REVIEW_THRESHOLD; no role is guessed

The role comes from evidence in the data, not from the file name: row grain (unique IDs vs one row per
period), a date on every row vs period labels, rows relative to the date span, columns that reproduce
another file's grouped totals, and the file format (a JSON/YAML config object is MASTER).

Outputs, both in the output data folder:
  data_profile.json  one profile per file (rows, columns, dtypes, null %, date range, sample rows),
                     cached by content hash so later steps and later runs reuse it
  file_roles.json    role, grain, time key, ID column, amount columns, confidence, evidence,
                     derived_from and overlaps_with relationships

Pure Python/pandas; no LLM calls.

    python -m vcfo.data_roles --input input --output output/data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .loader import _read_text_grid, _sign_from_type, parse_amount, parse_dates, parse_month_label
from .utils import write_json

PROFILER_VERSION = 1
REVIEW_THRESHOLD = 0.7
TOLERANCE = 0.01            # relative tolerance for "these figures are the same money"
ABS_TOLERANCE = 0.5         # absolute floor so rounding on small values is not a mismatch
SAMPLE_ROWS = 5

TRANSACTIONAL, AGGREGATE, MASTER, BALANCE = "TRANSACTIONAL", "AGGREGATE", "MASTER", "BALANCE"
NEEDS_REVIEW = "NEEDS_REVIEW"
ROLES = (TRANSACTIONAL, AGGREGATE, MASTER, BALANCE)

TABLE_EXTENSIONS = {".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".xls"}
CONFIG_EXTENSIONS = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg"}
SKIP_NAMES = {"readme.md", "readme.txt", "readme"}

PERIOD_GRAINS = ("day", "week", "month", "quarter", "year")
_FREQ = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
# median gap between distinct dates (days) -> grain
_GAP_BANDS = [("day", 0.5, 1.5), ("week", 6, 8), ("month", 27, 32), ("quarter", 88, 93), ("year", 360, 370)]

# ---------------------------------------------------------------- column-name vocabulary (tokens)
ID_TOKENS = {"id", "no", "num", "number", "code", "ref", "reference", "key", "uuid", "guid"}
TIME_TOKENS = {"date", "month", "period", "day", "quarter", "week", "time", "posted", "posting", "txn",
               "transaction", "invoice", "payment", "booking", "value", "order", "bill"}
SECONDARY_TIME_TOKENS = {"due", "expiry", "expires", "end", "birth", "dob", "signup", "created", "updated",
                         "modified", "incorporated", "joined", "start", "renewal"}
COUNT_TOKENS = {"count", "qty", "quantity", "volume", "headcount", "units", "days", "pct", "percent", "rate",
                "ratio", "growth", "margin", "score", "age", "year", "week", "seats", "users", "employees",
                "customers", "orders", "issued", "invoices", "transactions", "number", "num", "visits"}
MONEY_TOKENS = {"amount", "amt", "revenue", "sales", "expense", "expenses", "cost", "costs", "salary",
                "salaries", "rent", "balance", "total", "inflow", "inflows", "outflow", "outflows", "cash",
                "price", "fee", "fees", "payment", "payments", "mrr", "arr", "income", "profit", "debit",
                "credit", "collections", "receipts", "spend", "value", "net", "gross", "tax", "marketing",
                "software", "operations", "payroll", "opening", "closing"}
BALANCE_TOKENS = {"balance", "opening", "closing", "ending", "available", "runningbalance"}
DEBIT_TOKENS = {"debit", "debits", "withdrawal", "withdrawals", "out", "moneyout", "paidout"}
CREDIT_TOKENS = {"credit", "credits", "deposit", "deposits", "in", "moneyin", "paidin"}

_CODE_RE = re.compile(r"^[A-Za-z0-9]+(?:[-_/.][A-Za-z0-9]+)*$")
_MONEY_RE = re.compile(r"^\(?-?\d*\.?\d+\)?-?(?:cr|dr)?$", re.I)
_MONEY_STRIP = re.compile(r"(?i)^(?:rs\.?|inr|usd|eur|gbp|₹|\$|€|£)|,|\s|(?:₹|\$|€|£)")
_QUARTER_RE = re.compile(r"^(?:(\d{4})\s*[-/ ]?\s*Q([1-4])|Q([1-4])\s*[-/ ]?\s*'?(\d{2,4}))$", re.I)
_MONTH_LABEL_RE = re.compile(r"^(?:\d{4}[-/]\d{1,2}|\d{1,2}[-/]\d{4}|[A-Za-z]{3,9}[\s\-]?'?\d{2,4})$")
_DATE_RE = re.compile(
    r"^(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?.*)?"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}(?:\s+\d{1,2}:\d{2}.*)?"
    r"|\d{1,2}[\s\-][A-Za-z]{3,9}[\s\-,]+\d{2,4}"
    r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})$")
_NULLS = {"", "nan", "none", "null", "n/a", "na", "-", "--", "nat"}


def tokens(name: str) -> set[str]:
    """'invoice_ID' -> {'invoice', 'id'}; 'TotalRevenue' -> {'total', 'revenue'}."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    return {t for t in re.split(r"[^a-z0-9]+", spaced.lower()) if t}


# ================================================================ reading

@dataclass
class Source:
    """One logical table or config: a CSV, one Excel sheet, or a JSON/YAML file."""
    name: str
    path: Path
    fmt: str                     # csv | excel | json | yaml | toml | ini
    sheet: str | None = None


def discover_sources(input_dir: Path) -> list[Source]:
    out: list[Source] = []
    for p in sorted(Path(input_dir).iterdir()):
        if not p.is_file() or p.name.startswith(("~$", ".")) or p.name.lower() in SKIP_NAMES:
            continue
        ext = p.suffix.lower()
        if ext in {".csv", ".tsv", ".txt"}:
            out.append(Source(p.name, p, "csv"))
        elif ext in {".xlsx", ".xlsm", ".xls"}:
            try:
                sheets = pd.ExcelFile(p).sheet_names
            except Exception:  # noqa: BLE001 - unreadable workbook is profiled as an error entry
                sheets = [None]
            for sh in sheets:
                out.append(Source(p.name if len(sheets) == 1 else f"{p.name}[{sh}]", p, "excel", sh))
        elif ext in CONFIG_EXTENSIONS:
            out.append(Source(p.name, p, {".yml": "yaml"}.get(ext, ext[1:])))
    return out


def _clean_cell(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    return None if s.lower() in _NULLS else s


def _frame_from_grid(grid: pd.DataFrame) -> pd.DataFrame:
    grid = grid.dropna(how="all")
    if grid.empty:
        return pd.DataFrame()
    header = [(_clean_cell(h) or f"column_{i + 1}") for i, h in enumerate(grid.iloc[0].tolist())]
    seen: Counter[str] = Counter()
    unique = []
    for h in header:
        seen[h] += 1
        unique.append(h if seen[h] == 1 else f"{h}_{seen[h]}")
    body = grid.iloc[1:].map(_clean_cell)
    body.columns = unique
    body = body.dropna(how="all").reset_index(drop=True)
    return body.astype(object)


def _load_config(src: Source) -> Any:
    text = src.path.read_text(encoding="utf-8-sig", errors="replace")
    if src.fmt == "json":
        return json.loads(text)
    if src.fmt == "yaml":
        try:
            import yaml  # type: ignore[import-untyped]
            return yaml.safe_load(text)
        except ImportError:
            return {"_unparsed_yaml_keys": re.findall(r"^([A-Za-z_][\w\-]*)\s*:", text, flags=re.M)}
    if src.fmt == "toml":
        import tomllib
        return tomllib.loads(text)
    return {"_keys": re.findall(r"^\s*([A-Za-z_][\w.\-]*)\s*[=:]", text, flags=re.M)}


def _records_in(obj: Any) -> list[dict] | None:
    """A JSON list of records, or a dict whose single list-of-records value holds the data."""
    def is_records(v: Any) -> bool:
        return isinstance(v, list) and len(v) >= 2 and all(isinstance(r, dict) for r in v)
    if is_records(obj):
        return obj
    if isinstance(obj, dict):
        lists = [v for v in obj.values() if is_records(v)]
        if len(lists) == 1 and len(obj) <= 3:
            return lists[0]
    return None


def load_source(src: Source) -> tuple[pd.DataFrame | None, Any]:
    """Return (table, config_object). Exactly one is not None."""
    if src.fmt == "csv":
        rows = _read_text_grid(src.path)
        if not rows:
            return pd.DataFrame(), None
        width = max(len(r) for r in rows)
        grid = pd.DataFrame([r + [""] * (width - len(r)) for r in rows], dtype=object)
        return _frame_from_grid(grid), None
    if src.fmt == "excel":
        grid = pd.read_excel(src.path, sheet_name=src.sheet if src.sheet is not None else 0,
                             header=None, dtype=object)
        return _frame_from_grid(grid.dropna(axis=1, how="all")), None
    obj = _load_config(src)
    recs = _records_in(obj)
    if recs is not None:
        frame = pd.json_normalize(recs).astype(object).map(_clean_cell)
        return frame, None
    return None, obj


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ================================================================ value parsing

def parse_money_series(s: pd.Series) -> pd.Series:
    """Strict numeric parse: '1,234.50', '(500)', '$75', '250 DR' -> float; codes like 'TXN0001' -> NaN."""
    def one(v: Any) -> float:
        if v is None:
            return np.nan
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            return float(v)
        raw = str(v).strip()
        if not _MONEY_RE.match(_MONEY_STRIP.sub("", raw)):
            return np.nan
        return parse_amount(raw)
    return s.map(one).astype(float)


def _quarter_start(v: str) -> pd.Timestamp | None:
    m = _QUARTER_RE.match(v.strip())
    if not m:
        return None
    year = m.group(1) or m.group(4)
    q = int(m.group(2) or m.group(3))
    y = int(year)
    y = y + 2000 if y < 100 else y
    return pd.Timestamp(year=y, month=3 * (q - 1) + 1, day=1)


def parse_time_series(s: pd.Series) -> tuple[pd.Series, str | None, float]:
    """Parse a column of time values. Returns (timestamps, kind, parse_ratio).

    kind: 'date' (a calendar date on every row), 'month_label' ('2025-03', 'Mar 2025'),
    'quarter_label' ('2025-Q1') or None when the column is not a time column."""
    nn = s.dropna().astype(str).str.strip()
    empty = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    if nn.empty:
        return empty, None, 0.0
    families = {
        "quarter_label": nn.map(lambda v: bool(_QUARTER_RE.match(v))).mean(),
        "month_label": nn.map(lambda v: bool(_MONTH_LABEL_RE.match(v)) and bool(re.search(r"\d", v))).mean(),
        "date": nn.map(lambda v: bool(_DATE_RE.match(v))).mean(),
    }
    kind, ratio = max(families.items(), key=lambda kv: kv[1])
    if ratio < 0.9:
        return empty, None, float(ratio)
    out = empty.copy()
    if kind == "quarter_label":
        out[nn.index] = nn.map(_quarter_start).astype("datetime64[ns]")
    elif kind == "month_label":
        out[nn.index] = nn.map(parse_month_label).astype("datetime64[ns]")
    else:
        parsed, _ = parse_dates(nn)
        out[nn.index] = parsed
    ratio = float(out[nn.index].notna().mean())
    return out, (kind if ratio >= 0.9 else None), ratio


def to_period(ts: pd.Series, grain: str) -> pd.Series:
    return ts.dt.to_period(_FREQ[grain])


# ================================================================ profiling

def _gap_grain(distinct: pd.Series) -> tuple[str | None, float | None, float]:
    """Grain implied by the spacing of sorted distinct dates: (grain, median_gap_days, regularity)."""
    if len(distinct) < 2:
        return None, None, 0.0
    gaps = distinct.sort_values().diff().dropna().dt.days.astype(float)
    med = float(gaps.median())
    for grain, lo, hi in _GAP_BANDS:
        if lo <= med <= hi:
            return grain, med, float(((gaps >= lo) & (gaps <= hi)).mean())
    return None, med, 0.0


def _column_profile(name: str, s: pd.Series, n_rows: int) -> dict[str, Any]:
    nn = s.dropna()
    col: dict[str, Any] = {
        "name": name,
        "null_pct": round(100.0 * (1 - len(nn) / n_rows), 2) if n_rows else 100.0,
        "n_unique": int(nn.nunique()),
        "unique_ratio": round(nn.nunique() / len(nn), 4) if len(nn) else 0.0,
    }
    if nn.empty:
        col["dtype"] = "empty"
        return col
    nums = parse_money_series(nn)
    num_ratio = float(nums.notna().mean())
    ts, tkind, t_ratio = parse_time_series(nn)
    as_str = nn.astype(str)
    code_ratio = float(as_str.map(lambda v: bool(_CODE_RE.match(v)) and bool(re.search(r"\d", v))
                                  and bool(re.search(r"[A-Za-z]", v))).mean())
    if tkind is not None:
        col["dtype"] = {"date": "date", "month_label": "month", "quarter_label": "quarter"}[tkind]
        valid = ts.dropna()
        distinct = pd.Series(valid.unique())
        grain, med_gap, regularity = _gap_grain(distinct)
        col.update({
            "time_kind": tkind, "parse_ratio": round(t_ratio, 4),
            "min": valid.min().date().isoformat(), "max": valid.max().date().isoformat(),
            "n_distinct_times": int(len(distinct)),
            "rows_per_time": round(len(valid) / max(len(distinct), 1), 3),
            "period_start_ratio": round(float((valid.dt.day == 1).mean()), 4),
            "has_time_of_day": bool((valid.dt.hour + valid.dt.minute > 0).any()),
            "median_gap_days": med_gap, "gap_grain": grain, "gap_regularity": round(regularity, 4),
        })
    elif num_ratio >= 0.95:
        v = nums.dropna()
        col.update({
            "dtype": "numeric",
            "all_integer": bool((v == v.round()).all()),
            "min": float(v.min()), "max": float(v.max()), "sum": float(v.sum()),
            "has_negative": bool((v < 0).any()), "zero_ratio": round(float((v == 0).mean()), 4),
        })
    elif code_ratio >= 0.9:
        col["dtype"] = "code"
    elif col["n_unique"] <= max(12, 0.05 * len(nn)) and col["unique_ratio"] < 0.9:
        col["dtype"] = "categorical"
        col["values"] = sorted(map(str, nn.unique()))[:50]
    else:
        col["dtype"] = "text"
        col["avg_length"] = round(float(as_str.str.len().mean()), 1)
    return col


def _is_count_like(c: dict[str, Any]) -> bool:
    t = tokens(c["name"])
    if t & COUNT_TOKENS:
        return True
    if t & MONEY_TOKENS:
        return False
    return bool(c.get("all_integer")) and c.get("max", 0) <= 500 and not c.get("has_negative")


def _detect_semantics(cols: list[dict[str, Any]], n_rows: int) -> dict[str, Any]:
    """Pick the time key, ID column, amount / balance / count columns, direction and dimension columns."""
    by_name = {c["name"]: c for c in cols}
    # ---- time key: parses as time, preferably named like an event date, with few nulls
    time_cands = []
    for i, c in enumerate(cols):
        if c.get("dtype") not in ("date", "month", "quarter"):
            continue
        t = tokens(c["name"])
        score = c["parse_ratio"] - c["null_pct"] / 100.0 - 0.01 * i
        score += 0.3 if t & TIME_TOKENS else 0.0
        score -= 0.3 if t & SECONDARY_TIME_TOKENS else 0.0
        time_cands.append((score, c["name"]))
    time_key = max(time_cands)[1] if time_cands else None

    # ---- ID: unique, never null, not a time or plain amount; named like an ID or shaped like a code
    id_col = None
    id_cands = []
    for i, c in enumerate(cols):
        if c.get("dtype") in ("date", "month", "quarter", "empty") or n_rows < 2:
            continue
        if c["null_pct"] > 0 or c["unique_ratio"] < 1.0:
            continue
        named = bool(tokens(c["name"]) & ID_TOKENS)
        if c["dtype"] == "code" or (named and c["dtype"] in ("numeric", "text", "categorical")):
            id_cands.append((0 if named else 1, i, c["name"]))
    if id_cands:
        id_col = min(id_cands)[2]

    numeric = [c for c in cols if c.get("dtype") == "numeric" and c["name"] not in (id_col, time_key)
               and not (tokens(c["name"]) & ID_TOKENS)]
    counts = [c["name"] for c in numeric if _is_count_like(c)]
    money = [c["name"] for c in numeric if c["name"] not in counts]
    balances = [m for m in money if tokens(m) & BALANCE_TOKENS]
    debit = next((m for m in money if tokens(m) & DEBIT_TOKENS and m not in balances), None)
    credit = next((m for m in money if tokens(m) & CREDIT_TOKENS and m not in balances), None)

    direction = None
    for c in cols:
        if c.get("dtype") == "categorical" and c["name"] not in (time_key, id_col):
            signs = {_sign_from_type(v) for v in c.get("values", [])}
            if signs <= {-1, 1} and len(signs) == 2:
                direction = c["name"]
                break
    dims = [c["name"] for c in cols if c.get("dtype") == "categorical"
            and c["name"] not in (time_key, id_col, direction)]
    refs = [c["name"] for c in cols if c.get("dtype") == "code" and c["name"] != id_col]
    text = [c["name"] for c in cols if c.get("dtype") in ("text", "categorical", "code")
            and c["name"] != id_col]
    unique_text = [c["name"] for c in cols if c.get("dtype") == "text" and c["unique_ratio"] == 1.0
                   and c["null_pct"] == 0]
    return {
        "time_key": time_key, "time_kind": by_name[time_key]["time_kind"] if time_key else None,
        "id_column": id_col, "amount_columns": money, "balance_columns": balances,
        "count_columns": counts, "debit_column": debit, "credit_column": credit,
        "direction_column": direction, "dimension_columns": dims, "reference_columns": refs,
        "descriptive_columns": text, "unique_text_columns": unique_text,
    }


def _row_identities(frame: pd.DataFrame, money: list[str]) -> list[dict[str, Any]]:
    """Columns that equal a sum/difference of other columns on every row (total = a + b + c, net = in - out)."""
    if len(money) < 3 or len(frame) == 0:
        return []
    m = pd.DataFrame({c: parse_money_series(frame[c]).fillna(0.0) for c in money})
    out: list[dict[str, Any]] = []

    def holds(target: str, expr: pd.Series) -> bool:
        t = m[target]
        if (t == 0).all():
            return False
        tol = np.maximum(TOLERANCE * np.maximum(t.abs(), expr.abs()), ABS_TOLERANCE)
        return bool(((t - expr).abs() <= tol).mean() >= 0.95)

    for j, target in enumerate(money):
        found = None
        others = [c for c in money if c != target]
        for length in range(j, 1, -1):                       # contiguous columns just before target
            window = money[j - length:j]
            if holds(target, m[window].sum(axis=1)):
                found = {"column": target, "equals": " + ".join(window), "terms": [(c, 1) for c in window]}
                break
        if found is None:
            for a_i, a in enumerate(others):
                for b in others[a_i + 1:]:
                    if holds(target, m[a] + m[b]):
                        found = {"column": target, "equals": f"{a} + {b}", "terms": [(a, 1), (b, 1)]}
                    elif holds(target, m[a] - m[b]):
                        found = {"column": target, "equals": f"{a} - {b}", "terms": [(a, 1), (b, -1)]}
                    elif holds(target, m[b] - m[a]):
                        found = {"column": target, "equals": f"{b} - {a}", "terms": [(b, 1), (a, -1)]}
                    if found:
                        break
                if found:
                    break
        if found:
            out.append(found)
    return out


def _running_balance(frame: pd.DataFrame, sem: dict[str, Any]) -> dict[str, Any] | None:
    """Does a balance column move row by row with the signed flow (a statement)? Checks both row orders."""
    if not sem["balance_columns"] or len(frame) < 3:
        return None
    bal = parse_money_series(frame[sem["balance_columns"][0]])
    flows = None
    if sem["debit_column"] or sem["credit_column"]:
        cr = parse_money_series(frame[sem["credit_column"]]).fillna(0) if sem["credit_column"] else 0.0
        dr = parse_money_series(frame[sem["debit_column"]]).fillna(0) if sem["debit_column"] else 0.0
        flows = cr - dr.abs() if isinstance(dr, pd.Series) else cr
    else:
        flow_cols = [c for c in sem["amount_columns"] if c not in sem["balance_columns"]]
        if not flow_cols:
            return None
        flows = parse_money_series(frame[flow_cols[0]])
        if sem["direction_column"]:
            flows = flows.abs() * frame[sem["direction_column"]].map(_sign_from_type).replace(0, 1)
    for order, (b, f) in {"top-down": (bal, flows), "bottom-up": (bal[::-1].reset_index(drop=True),
                                                                   flows[::-1].reset_index(drop=True))}.items():
        expected = b.shift(1) + f
        ok = ((b - expected).abs() <= np.maximum(TOLERANCE * b.abs(), ABS_TOLERANCE))[1:]
        if len(ok) and ok.mean() >= 0.9:
            return {"balance_column": sem["balance_columns"][0], "order": order, "match_ratio": round(ok.mean(), 4)}
    return None


def _months_in_span(lo: str, hi: str) -> float:
    a, b = pd.Timestamp(lo), pd.Timestamp(hi)
    return max((b - a).days / 30.4375, 0.0) + 1.0


def profile_source(src: Source, frame: pd.DataFrame | None, config: Any, sha: str) -> dict[str, Any]:
    base = {"file": src.name, "path": str(src.path), "format": src.fmt, "sheet": src.sheet, "sha256": sha,
            "size_bytes": src.path.stat().st_size, "profiler_version": PROFILER_VERSION}
    if frame is None:
        keys = list(config.keys()) if isinstance(config, dict) else []
        return {**base, "kind": "config", "rows": 0, "columns": [], "top_level_keys": keys[:100],
                "config_type": type(config).__name__}
    n = len(frame)
    cols = [_column_profile(str(c), frame[c], n) for c in frame.columns]
    sem = _detect_semantics(cols, n)
    by_name = {c["name"]: c for c in cols}
    tk = sem["time_key"]
    date_range = None
    if tk:
        tc = by_name[tk]
        date_range = {"column": tk, "start": tc["min"], "end": tc["max"],
                      "months_in_span": round(_months_in_span(tc["min"], tc["max"]), 2)}
    sample = frame.head(SAMPLE_ROWS).where(frame.head(SAMPLE_ROWS).notna(), None).to_dict(orient="records")
    return {
        **base, "kind": "table", "rows": n, "columns": [c["name"] for c in cols],
        "dtypes": {c["name"]: c.get("dtype") for c in cols},
        "null_pct": {c["name"]: c["null_pct"] for c in cols},
        "date_range": date_range, "column_stats": cols, "semantics": sem,
        "row_identities": _row_identities(frame, sem["amount_columns"]),
        "running_balance": _running_balance(frame, sem),
        "sample_rows": sample,
    }


# ================================================================ grain

def detect_grain(p: dict[str, Any], frame_dims_unique: bool | None = None) -> tuple[str | None, list[str]]:
    """Grain of a table: 'event' or a period grain. Returns (grain, evidence)."""
    sem = p["semantics"]
    tk = sem["time_key"]
    if not tk:
        return None, ["no time column"]
    tc = next(c for c in p["column_stats"] if c["name"] == tk)
    kind = tc["time_kind"]
    rows_per_time = tc["rows_per_time"]
    ev: list[str] = []
    if sem["id_column"] and rows_per_time > 1.0:
        return "event", [f"unique ID '{sem['id_column']}' with {rows_per_time:.2f} rows per '{tk}' value"]
    label_grain = {"month_label": "month", "quarter_label": "quarter"}.get(kind)
    gap_grain = tc.get("gap_grain")
    aligned = kind != "date" or (tc["period_start_ratio"] >= 0.99 and not tc["has_time_of_day"])
    if rows_per_time <= 1.0:
        if label_grain:
            return label_grain, [f"'{tk}' holds {label_grain} labels, one row per {label_grain}"]
        if gap_grain and tc["gap_regularity"] >= 0.8:
            if gap_grain in ("month", "quarter", "year") and not aligned:
                ev.append(f"'{tk}' dates are ~{tc['median_gap_days']:.0f} days apart but not on period starts")
            return gap_grain, ev + [f"one row per '{tk}' value, spaced ~{tc['median_gap_days']:.0f} days "
                                    f"({gap_grain}ly, {tc['gap_regularity']:.0%} regular)"]
        if sem["id_column"]:
            return "event", [f"unique ID '{sem['id_column']}', irregular dates"]
        return "event", [f"one row per '{tk}' value at irregular spacing"]
    # several rows per time value and no ID: a long-format summary if period-aligned and keyed by a dimension
    if (label_grain or (aligned and gap_grain in ("month", "quarter", "year"))) and frame_dims_unique:
        g = label_grain or gap_grain
        return g, [f"{rows_per_time:.1f} rows per {g}, each a distinct (period, {', '.join(sem['dimension_columns'])})"
                   " combination: long-format summary"]
    return "event", [f"{rows_per_time:.2f} rows per '{tk}' value (repeated dates)"]


def _dims_unique(frame: pd.DataFrame, sem: dict[str, Any]) -> bool:
    dims = sem["dimension_columns"]
    if not dims or not sem["time_key"]:
        return False
    return not frame.duplicated(subset=[sem["time_key"], *dims]).any()


def _periods_in_span(p: dict[str, Any], grain: str) -> int:
    dr = p["date_range"]
    lo, hi = pd.Timestamp(dr["start"]), pd.Timestamp(dr["end"])
    if grain == "event":
        grain = "month"
    return int(len(pd.period_range(lo.to_period(_FREQ[grain]), hi.to_period(_FREQ[grain]))))


# ================================================================ relationships

@dataclass
class TableCtx:
    src: Source
    profile: dict[str, Any]
    _frame: pd.DataFrame | None = None
    grain: str | None = None
    grain_evidence: list[str] = field(default_factory=list)
    _series: dict[str, dict[str, pd.Series]] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.src.name

    @property
    def sem(self) -> dict[str, Any]:
        return self.profile["semantics"]

    def frame(self) -> pd.DataFrame:
        if self._frame is None:
            self._frame, _ = load_source(self.src)
        return self._frame

    def times(self) -> pd.Series:
        ts, _, _ = parse_time_series(self.frame()[self.sem["time_key"]])
        return ts

    def flow_columns(self) -> list[str]:
        return [c for c in self.sem["amount_columns"] if c not in self.sem["balance_columns"]]

    def grouped_series(self, grain: str) -> dict[str, pd.Series]:
        """Candidate per-period totals from an event table: overall, by direction, by each dimension."""
        if grain in self._series:
            return self._series[grain]
        f = self.frame()
        per = to_period(self.times(), grain)
        out: dict[str, pd.Series] = {}
        direction = self.sem["direction_column"]
        sign = f[direction].map(_sign_from_type) if direction else None
        groupers = [c for c in self.sem["dimension_columns"]]
        groupers.sort(key=lambda c: f[c].nunique())
        for col in self.flow_columns():
            v = parse_money_series(f[col])
            base = pd.DataFrame({"p": per, "v": v})
            variants = {f"sum({col})": base}
            if direction is not None:
                variants[f"net sum({col}) (in - out by '{direction}')"] = base.assign(v=v.abs() * sign.replace(0, 1))
                for val in sorted(f[direction].dropna().unique()):
                    variants[f"sum({col}) where {direction} = '{val}'"] = base[f[direction] == val]
            elif (v < 0).any() and (v > 0).any():
                variants[f"sum({col}) of inflows (> 0)"] = base[v > 0]
                variants[f"sum({col}) of outflows (< 0)"] = base[v < 0]
            for g in groupers:
                if f[g].nunique() > 60:
                    continue
                for val, idx in f.groupby(g).groups.items():
                    variants[f"sum({col}) where {g} = '{val}'"] = base.loc[idx]
                    if direction is not None:
                        for dval in sorted(f.loc[idx, direction].dropna().unique()):
                            sub = base.loc[idx][f.loc[idx, direction] == dval]
                            variants[f"sum({col}) where {g} = '{val}' and {direction} = '{dval}'"] = sub
            for label, d in variants.items():
                s = d.dropna().groupby("p")["v"].sum()
                if len(s) and s.abs().sum() > 0:
                    out[label] = s
        self._series[grain] = out
        return out

    def period_table(self) -> pd.DataFrame:
        """Aggregate table as period x figure; long-format summaries are pivoted wide."""
        f = self.frame()
        per = to_period(self.times(), self.grain)
        money = pd.DataFrame({c: parse_money_series(f[c]) for c in self.sem["amount_columns"]})
        money["_p"] = per
        if self.sem["dimension_columns"] and money["_p"].duplicated().any():
            dim = self.sem["dimension_columns"][0]
            money[dim] = f[dim]
            wide = money.pivot_table(index="_p", columns=dim, values=self.sem["amount_columns"], aggfunc="sum")
            wide.columns = [f"{a}[{dim}={b}]" for a, b in wide.columns]
            return wide
        return money.dropna(subset=["_p"]).groupby("_p").sum(min_count=1)


def _series_match(a: pd.Series, t: pd.Series, t_span: pd.PeriodIndex) -> str | None:
    """'same' / 'negated' if t reproduces a on every overlapping period within tolerance."""
    a = a.dropna()
    periods = a.index.intersection(t_span)
    if len(periods) < min(3, len(a)) or len(periods) < 0.5 * len(a):
        return None
    av = a.loc[periods].astype(float)
    if av.abs().sum() == 0:
        return None
    tv = t.reindex(periods, fill_value=0.0).astype(float)
    for sign, label in ((1, "same"), (-1, "negated")):
        tol = np.maximum(TOLERANCE * np.maximum(av.abs(), tv.abs()), ABS_TOLERANCE)
        if ((av - sign * tv).abs() <= tol).all():
            return label
    return None


def _close_identities(matched: set[str], identities: list[dict[str, Any]]) -> dict[str, str]:
    """Columns reproducible because every term of their row identity is reproducible."""
    extra: dict[str, str] = {}
    changed = True
    while changed:
        changed = False
        for ident in identities:
            col = ident["column"]
            if col not in matched and col not in extra and \
                    all(term in matched or term in extra for term, _ in ident["terms"]):
                extra[col] = f"row identity {col} = {ident['equals']}"
                changed = True
    return extra


def find_derivations(agg: TableCtx, events: list[TableCtx]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Which event tables reproduce this aggregate's columns when grouped by its period (within 1%)."""
    table = agg.period_table()
    figures = [c for c in table.columns if table[c].abs().sum() > 0]
    zero_cols = [c for c in table.columns if c not in figures]
    identities = agg.profile.get("row_identities", [])
    derived: list[dict[str, Any]] = []
    all_matched: dict[str, str] = {}
    for ev in events:
        if not ev.flow_columns():
            continue
        series = ev.grouped_series(agg.grain)
        span = pd.period_range(*(pd.Timestamp(ev.profile["date_range"][k]).to_period(_FREQ[agg.grain])
                                 for k in ("start", "end")))
        matched: dict[str, str] = {}
        for col in figures:
            for label, s in series.items():
                how = _series_match(table[col], s, span)
                if how:
                    matched[col] = label + (" by " + agg.grain) + (" (sign flipped)" if how == "negated" else "")
                    break
        if matched:
            via = _close_identities(set(matched), identities)
            cover = (len(matched) + len(via)) / len(figures)
            derived.append({"source": ev.name, "coverage": round(cover, 4),
                            "matched_columns": {**matched, **via},
                            "unmatched_columns": [c for c in figures if c not in matched and c not in via]})
            all_matched.update(matched)
    via_all = _close_identities(set(all_matched), identities)
    combined = (len(all_matched) + len(via_all)) / len(figures) if figures else 0.0
    summary = {"combined_coverage": round(combined, 4), "figures_checked": len(figures),
               "all_zero_columns": zero_cols,
               "unexplained_columns": [c for c in figures if c not in all_matched and c not in via_all]}
    return sorted(derived, key=lambda d: -d["coverage"]), summary


def find_event_overlaps(a: TableCtx, b: TableCtx) -> dict[str, Any] | None:
    """Two event tables describing the same money: a key in b points at a's IDs (or vice versa), and the
    linked amounts agree; or, without a key, most amounts in the smaller table recur in the larger one."""
    for x, y in ((a, b), (b, a)):
        if not x.sem["id_column"]:
            continue
        ids = set(x.frame()[x.sem["id_column"]].dropna().astype(str))
        for ref in y.sem["reference_columns"] + [c for c in y.sem["descriptive_columns"]
                                                 if c not in y.sem["reference_columns"]]:
            refs = y.frame()[ref].dropna().astype(str)
            hits = refs[refs.isin(ids)]
            if len(hits) < 3:
                continue
            share_of_ids = hits.nunique() / max(len(ids), 1)
            share_of_refs = len(hits) / max(len(refs), 1)
            if max(share_of_ids, share_of_refs) < 0.5:
                continue
            result = {"file": y.name if x is a else x.name, "type": "same_money_linked_by_key",
                      "link": f"{y.name}.{ref} -> {x.name}.{x.sem['id_column']}",
                      "linked_rows": int(len(hits)), "share_of_ids_referenced": round(share_of_ids, 4)}
            best = None
            for xa in x.flow_columns():
                for ya in y.flow_columns():
                    left = pd.DataFrame({"k": x.frame()[x.sem["id_column"]].astype(str),
                                         "xa": parse_money_series(x.frame()[xa]).abs()})
                    right = pd.DataFrame({"k": y.frame()[ref].astype(str),
                                          "ya": parse_money_series(y.frame()[ya]).abs()})
                    right = right[right["k"].isin(ids)].groupby("k", as_index=False)["ya"].sum()
                    j = left.merge(right, on="k")
                    if j.empty:
                        continue
                    ok = (j["xa"] - j["ya"]).abs() <= np.maximum(TOLERANCE * j[["xa", "ya"]].max(axis=1),
                                                                 ABS_TOLERANCE)
                    if best is None or ok.mean() > best[0]:
                        best = (float(ok.mean()), xa, ya, float(j["ya"].sum()))
            if best:
                result.update({"amount_columns": [best[1], best[2]], "amount_match_ratio": round(best[0], 4),
                               "linked_amount": round(best[3], 2)})
            return result
    # no key: compare the multiset of amounts
    xs, ys = a.flow_columns(), b.flow_columns()
    if xs and ys:
        av = Counter(parse_money_series(a.frame()[xs[0]]).abs().round(2).dropna())
        bv = Counter(parse_money_series(b.frame()[ys[0]]).abs().round(2).dropna())
        small = min(sum(av.values()), sum(bv.values()))
        if small >= 5:
            common = sum((av & bv).values())
            if common / small >= 0.8:
                return {"file": b.name, "type": "same_money_matching_amounts",
                        "amount_columns": [xs[0], ys[0]], "amount_match_ratio": round(common / small, 4)}
    return None


def find_equal_figures(a: TableCtx, b: TableCtx) -> dict[str, Any] | None:
    """Two aggregates at the same grain that carry the same figure (double-count risk)."""
    if a.grain != b.grain:
        return None
    ta, tb = a.period_table(), b.period_table()
    pairs = []
    for ca in ta.columns:
        for cb in tb.columns:
            if _series_match(ta[ca], tb[cb].dropna(), tb.index) == "same" and \
                    _series_match(tb[cb], ta[ca].dropna(), ta.index) == "same":
                pairs.append([ca, cb])
    if not pairs:
        return None
    return {"file": b.name, "type": "same_figures", "columns": pairs}


OPENING_TOKENS = {"opening", "beginning", "starting", "start"}
CLOSING_TOKENS = {"closing", "ending", "end"}


def _period_balances(ctx: TableCtx) -> dict[str, Any] | None:
    """First opening balance and last closing balance of a period table (e.g. a monthly cash summary)."""
    bal = ctx.sem["balance_columns"]
    opening = next((c for c in bal if tokens(c) & OPENING_TOKENS), None)
    closing = next((c for c in bal if tokens(c) & CLOSING_TOKENS), None)
    if not (opening or closing):
        return None
    table = ctx.period_table().sort_index()
    out: dict[str, Any] = {"grain": ctx.grain}
    if opening and table[opening].notna().any():
        first = table[opening].first_valid_index()
        out["opening"] = {"column": opening, "period": str(first), "value": float(table.at[first, opening])}
    if closing and table[closing].notna().any():
        last = table[closing].last_valid_index()
        out["closing"] = {"column": closing, "period": str(last), "value": float(table.at[last, closing])}
    return out


# ================================================================ scoring

def _score(p: dict[str, Any], grain: str | None, derived_cover: float, any_derived: bool) -> tuple[dict[str, float], list[str]]:
    """Evidence-weighted score per role in [0, 1] and the evidence lines that produced them."""
    ev: list[str] = []
    if p["kind"] == "config":
        ev.append(f"{p['format'].upper()} configuration object ({p['config_type']}) with keys "
                  f"{', '.join(map(str, p['top_level_keys'][:8]))}{'...' if len(p['top_level_keys']) > 8 else ''}")
        return {TRANSACTIONAL: 0.0, AGGREGATE: 0.0, MASTER: 0.95, BALANCE: 0.0}, ev
    sem = p["semantics"]
    rows = p["rows"]
    has_time = sem["time_key"] is not None
    flows = [c for c in sem["amount_columns"] if c not in sem["balance_columns"]]
    n_money, n_bal = len(sem["amount_columns"]), len(sem["balance_columns"])
    idcol = sem["id_column"]
    period_grain = grain in PERIOD_GRAINS
    tk = sem["time_key"]
    tc = next((c for c in p["column_stats"] if c["name"] == tk), None)
    rows_per_month = rows / p["date_range"]["months_in_span"] if has_time else None
    rows_per_period = rows / max(_periods_in_span(p, grain), 1) if has_time and grain else None
    non_numeric = sum(1 for c in p["column_stats"] if c.get("dtype") not in ("numeric",)) / max(len(p["columns"]), 1)
    rb = p.get("running_balance")

    ev.append(f"{rows} rows x {len(p['columns'])} columns")
    ev.append(f"time key: '{tk}' ({tc['time_kind']}, {p['date_range']['start']} to {p['date_range']['end']}, "
              f"{rows_per_month:.1f} rows per month of span)" if has_time else "no date or period column")
    ev.append(f"unique ID column '{idcol}'" if idcol else "no unique ID column")
    ev.append(f"money columns: {', '.join(sem['amount_columns']) or 'none'}"
              + (f"; counts/ratios ignored: {', '.join(sem['count_columns'])}" if sem["count_columns"] else ""))
    for ident in p.get("row_identities", []):
        ev.append(f"row identity: {ident['column']} = {ident['equals']}")
    if rb:
        ev.append(f"running balance: '{rb['balance_column']}' moves with each row's flow "
                  f"({rb['match_ratio']:.0%} of rows, {rb['order']})")

    t = 0.0
    t += 0.30 if grain == "event" else 0.0
    t += 0.25 if idcol else 0.0
    t += 0.15 if rows_per_month is not None and rows_per_month >= 3 else 0.0
    t += 0.15 if 1 <= len(flows) <= 4 else 0.0
    t += 0.10 if sem["descriptive_columns"] else 0.0
    t += 0.05 if tc is not None and tc["time_kind"] == "date" and tc["rows_per_time"] > 1 else 0.0
    if not flows:
        t *= 0.25
    if not has_time:
        t *= 0.5
    if rb:
        t *= 0.6

    a = 0.0
    a += 0.30 if period_grain else 0.0
    a += 0.15 if tc is not None and (tc["time_kind"] != "date" or tc["period_start_ratio"] >= 0.99) else 0.0
    a += 0.15 if rows_per_period is not None and period_grain and rows_per_period <= 1.2 else 0.0
    a += 0.15 if period_grain and rows_per_period is not None and rows_per_period > 1.2 else 0.0  # long format
    a += 0.10 if not idcol else 0.0
    a += 0.10 if len(flows) >= 3 else 0.0
    a += 0.10 if p.get("row_identities") else 0.0
    a += 0.25 if derived_cover >= 0.5 else (0.10 if any_derived else 0.0)
    if not has_time:
        a *= 0.3
    if not sem["amount_columns"]:
        a *= 0.3
    if n_money and n_bal / n_money >= 0.5:
        a *= 0.6

    m = 0.0
    m += 0.35 if not has_time else (0.20 if not sem["amount_columns"] else 0.0)
    m += 0.25 if not sem["amount_columns"] else 0.0
    m += 0.15 if non_numeric >= 0.5 else 0.0
    m += 0.15 if idcol or sem["unique_text_columns"] else 0.0
    m += 0.05 if rows <= 1000 else 0.0
    if grain == "event" and flows:
        m *= 0.3

    b = 0.0
    if n_bal:
        b += 0.15
        b += 0.40 if n_bal / n_money >= 0.5 else 0.0
        b += 0.15 if n_bal == n_money else 0.0
        b += 0.35 if rb else 0.0
        b += 0.10 if has_time else 0.0
        # dated events whose own flows move the balance: a bank statement (used as a ledger by
        # select_money_sources), also when it carries a cheque / reference number
        b += 0.40 if rb and grain == "event" and flows else 0.0

    scores = {TRANSACTIONAL: t, AGGREGATE: a, MASTER: m, BALANCE: b}
    return {k: round(min(v, 1.0), 4) for k, v in scores.items()}, ev


def _confidence(scores: dict[str, float]) -> tuple[str, float]:
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (top, s1), (_, s2) = ranked[0], ranked[1]
    return top, round(max(0.0, min(1.0, s1 - 0.5 * s2)), 4)


# ================================================================ driver

def build_profiles(input_dir: Path, cache_path: Path | None = None) -> tuple[list[Source], dict[str, dict], dict]:
    """Profile every source once; reuse cached profiles whose file hash and profiler version match."""
    cache: dict[str, dict] = {}
    if cache_path and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8")).get("files", {})
        except (json.JSONDecodeError, OSError):
            cache = {}
    sources = discover_sources(input_dir)
    profiles: dict[str, dict] = {}
    frames: dict[str, pd.DataFrame] = {}
    for src in sources:
        sha = _sha256(src.path)
        cached = cache.get(src.name)
        if cached and cached.get("sha256") == sha and cached.get("profiler_version") == PROFILER_VERSION:
            profiles[src.name] = {**cached, "from_cache": True}
            continue
        try:
            frame, cfg = load_source(src)
        except Exception as exc:  # noqa: BLE001 - an unreadable file is reported, not fatal
            profiles[src.name] = {"file": src.name, "path": str(src.path), "format": src.fmt, "sha256": sha,
                                  "profiler_version": PROFILER_VERSION, "kind": "error", "error": str(exc),
                                  "rows": 0, "columns": []}
            continue
        profiles[src.name] = profile_source(src, frame, cfg, sha)
        profiles[src.name]["from_cache"] = False
        if frame is not None:
            frames[src.name] = frame
    if cache_path:
        write_json(cache_path, {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "profiler_version": PROFILER_VERSION,
                                "files": {k: {kk: vv for kk, vv in v.items() if kk != "from_cache"}
                                          for k, v in profiles.items()}})
    return sources, profiles, frames


def assign_roles(input_dir: Path, output_dir: Path | None = None) -> dict[str, Any]:
    """Profile, classify and relate every input file. Writes data_profile.json and file_roles.json
    to output_dir when given. Returns the file_roles document."""
    input_dir = Path(input_dir)
    out_dir = Path(output_dir) if output_dir else None
    sources, profiles, frames = build_profiles(input_dir, out_dir / "data_profile.json" if out_dir else None)

    tables: dict[str, TableCtx] = {}
    for src in sources:
        p = profiles[src.name]
        if p["kind"] != "table":
            continue
        ctx = TableCtx(src, p, frames.get(src.name))
        dims_unique = _dims_unique(ctx.frame(), p["semantics"]) if p["semantics"]["time_key"] else None
        ctx.grain, ctx.grain_evidence = detect_grain(p, dims_unique)
        tables[src.name] = ctx

    has_money = lambda c: bool(c.sem["amount_columns"]) and c.sem["time_key"] is not None  # noqa: E731
    events = [c for c in tables.values() if c.grain == "event" and has_money(c) and c.flow_columns()]
    aggs = [c for c in tables.values() if c.grain in PERIOD_GRAINS and has_money(c)]

    derivations: dict[str, tuple[list, dict]] = {}
    for agg in aggs:
        derivations[agg.name] = find_derivations(agg, [e for e in events if e.name != agg.name])

    overlaps: dict[str, list[dict[str, Any]]] = {name: [] for name in profiles}
    for i, x in enumerate(events):
        for y in events[i + 1:]:
            hit = find_event_overlaps(x, y)
            if hit:
                other = hit["file"]
                overlaps[x.name if other == y.name else y.name].append(hit)
                overlaps[other].append({**hit, "file": x.name if other == y.name else y.name})
    for i, x in enumerate(aggs):
        for y in aggs[i + 1:]:
            hit = find_equal_figures(x, y)
            if hit:
                overlaps[x.name].append(hit)
                overlaps[y.name].append({**hit, "file": x.name, "columns": [[b, a] for a, b in hit["columns"]]})

    entries: list[dict[str, Any]] = []
    relationships: list[str] = []
    for src in sources:
        p = profiles[src.name]
        if p["kind"] == "error":
            entries.append({"file": src.name, "role": NEEDS_REVIEW, "needs_review": True, "confidence": 0.0,
                            "evidence": [f"could not read file: {p['error']}"], "derived_from": [],
                            "overlaps_with": [], "grain": None, "time_key": None, "id_column": None,
                            "amount_columns": [], "role_scores": {}})
            continue
        ctx = tables.get(src.name)
        grain = ctx.grain if ctx else None
        derived, dsum = derivations.get(src.name, ([], {}))
        scores, evidence = _score(p, grain, dsum.get("combined_coverage", 0.0), bool(derived))
        if ctx:
            evidence += [f"grain: {e}" for e in ctx.grain_evidence]
        for d in derived:
            evidence.append(f"{len(d['matched_columns'])} figure(s) reproduced from {d['source']} "
                            f"({d['coverage']:.0%} of non-zero figures)")
            verb = "is derived from" if d["coverage"] >= 0.5 else "is partly derived from"
            relationships.append(f"{src.name} {verb} {d['source']} "
                                 f"({', '.join(d['matched_columns'])})")
        if dsum.get("all_zero_columns"):
            evidence.append(f"all-zero columns not checked: {', '.join(dsum['all_zero_columns'])}")
        for o in overlaps.get(src.name, []):
            if o["type"] == "same_figures":
                evidence.append(f"same figures as {o['file']}: " + ", ".join(f"{a}={b}" for a, b in o["columns"]))
            else:
                evidence.append(f"describes the same money as {o['file']} ({o.get('link', 'matching amounts')})")
        for o in overlaps.get(src.name, []):
            if o["type"] != "same_figures" and src.name < o["file"]:
                relationships.append(f"{src.name} and {o['file']} describe the same money "
                                     f"({o.get('link', 'matching amounts')}); do not add both")
            elif o["type"] == "same_figures" and src.name < o["file"]:
                relationships.append(f"{src.name} and {o['file']} carry the same figures "
                                     f"({', '.join(f'{a}={b}' for a, b in o['columns'])})")
        balances = _period_balances(ctx) if ctx and grain in PERIOD_GRAINS else None
        best, conf = _confidence(scores)
        review = conf < REVIEW_THRESHOLD
        if review:
            evidence.append(f"confidence {conf:.2f} is below {REVIEW_THRESHOLD}: role left for review")
        sem = p.get("semantics", {})
        entries.append({
            "file": src.name,
            "role": NEEDS_REVIEW if review else best,
            "needs_review": review,
            "confidence": conf,
            "rows": p.get("rows"),
            "date_range": p.get("date_range"),
            "period_balances": balances,
            "grain": grain,
            "time_key": sem.get("time_key"),
            "id_column": sem.get("id_column"),
            "amount_columns": sem.get("amount_columns", []),
            "balance_columns": sem.get("balance_columns", []),
            "running_balance": p.get("running_balance"),
            "direction_column": sem.get("direction_column"),
            "role_scores": scores,
            "evidence": evidence,
            "derived_from": derived,
            "derivation_summary": dsum or None,
            "overlaps_with": overlaps.get(src.name, []),
        })

    doc = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input_dir": str(input_dir),
        "review_threshold": REVIEW_THRESHOLD,
        "tolerance": TOLERANCE,
        "files": entries,
        "relationships": relationships,
        "needs_review": [e["file"] for e in entries if e["needs_review"]],
    }
    if out_dir:
        write_json(out_dir / "file_roles.json", doc)
    return doc


def select_money_sources(doc: dict[str, Any]) -> dict[str, Any]:
    """Decide which files feed the single money table, so each amount of money is counted once.

    Rules, in order:
      MASTER                       excluded: reference data, not money movements
      BALANCE without flow columns excluded: point-in-time balances are not flows
      TRANSACTIONAL / statements   used, except when two ledgers describe the same money: the ledger
                                   whose key points at the other's IDs (the cash/settlement ledger) is kept,
                                   the referenced documents (e.g. invoices) are excluded; with no key, the
                                   larger file is kept
      AGGREGATE                    excluded when at least half of its figures are reproduced by the event
                                   files (it is a summary of money already counted); otherwise used, since
                                   it is the only record of that money
      NEEDS_REVIEW                 excluded (no guessing), unless no other file is usable
      Bank statement present       an event ledger whose running balance follows its own flows holds every cash
                                   movement of the account, so files without one (order lists, invoices, MIS
                                   summaries) describe money already in it or not yet paid: excluded

    Also reports opening_cash: the opening balance of a period summary whose first period is the
    period the used ledgers start in (with its last closing balance as a cross-check), or None.

    Returns {"use": [file, ...], "excluded": {file: reason}, "warnings": [str], "opening_cash": {...}|None}."""
    entries = {e["file"]: e for e in doc["files"]}
    use: list[str] = []
    excluded: dict[str, str] = {}
    warnings: list[str] = []

    def flows(e: dict[str, Any]) -> list[str]:
        return [c for c in e.get("amount_columns", []) if c not in e.get("balance_columns", [])]

    events = [n for n, e in entries.items() if e["role"] == TRANSACTIONAL
              or (e["role"] == BALANCE and e.get("grain") == "event" and flows(e))]
    dropped_events: dict[str, str] = {}
    for name in sorted(events):
        for o in entries[name].get("overlaps_with", []):
            other = o["file"]
            if other not in events or name in dropped_events or other in dropped_events:
                continue
            if o["type"] == "same_money_linked_by_key":
                referrer = o["link"].split(" -> ")[0].rsplit(".", 1)[0]
                keep = referrer if referrer in (name, other) else name
            else:
                keep = max((name, other), key=lambda n: entries[n].get("rows", 0) or 0)
            drop = other if keep == name else name
            dropped_events[drop] = (f"describes the same money as {keep} ({o.get('link', 'matching amounts')}); "
                                    f"{keep} is kept as the cash ledger so the money is counted once")

    statements = [n for n in events if n not in dropped_events and entries[n].get("grain") == "event"
                  and (entries[n].get("running_balance") or {}).get("match_ratio", 0.0) >= 0.95]

    for name, e in entries.items():
        role = e["role"]
        if role == MASTER:
            excluded[name] = "reference data (MASTER), not money movements"
        elif role == NEEDS_REVIEW:
            excluded[name] = f"role unclear (confidence {e['confidence']:.2f}); left out rather than guessed"
        elif role == BALANCE and name not in events:
            excluded[name] = "point-in-time balances (BALANCE), not money flows"
        elif name in dropped_events:
            excluded[name] = dropped_events[name]
        elif statements and name not in statements and not (
                role == AGGREGATE and (e.get("derivation_summary") or {}).get("combined_coverage", 0.0) >= 0.5):
            excluded[name] = (f"not a cash ledger; {', '.join(statements)} is a bank statement with a running "
                              "balance and already holds every cash movement")
        elif role == AGGREGATE:
            cover = (e.get("derivation_summary") or {}).get("combined_coverage", 0.0)
            sources = [d["source"] for d in e.get("derived_from", [])]
            if events and cover >= 0.5:
                excluded[name] = (f"summary of money already in {', '.join(sources)} "
                                  f"({cover:.0%} of its figures reproduced)")
            else:
                use.append(name)
                if events:
                    warnings.append(f"{name} is a summary not reproduced by the transaction files; it is used, "
                                    "but check it does not repeat money already in them")
        else:
            use.append(name)

    if not use:
        review = [n for n, e in entries.items() if e["role"] == NEEDS_REVIEW and e.get("amount_columns")]
        for n in review:
            use.append(n)
            excluded.pop(n, None)
            warnings.append(f"{n} has an unclear role but is the only usable data, so it is used; review it")
    # Opening cash: a summary we leave out may still be the only record of the cash balance. Take its
    # opening balance when its first period is the period in which the ledgers we use start.
    opening_cash = None
    used_events = [n for n in use if n in events and entries[n].get("date_range")]
    if used_events:
        start = min(pd.Timestamp(entries[n]["date_range"]["start"]) for n in used_events)
        end = max(pd.Timestamp(entries[n]["date_range"]["end"]) for n in used_events)
        for n, e in sorted(entries.items()):
            pb = e.get("period_balances") or {}
            op = pb.get("opening")
            if op and str(start.to_period(_FREQ[pb["grain"]])) == op["period"]:
                opening_cash = {**op, "file": n}
                cl = pb.get("closing")
                if cl and str(end.to_period(_FREQ[pb["grain"]])) == cl["period"]:
                    opening_cash["closing_reference"] = cl
                break
    agg_used = [n for n in use if entries[n]["role"] == AGGREGATE]
    for n in agg_used:
        for o in entries[n].get("overlaps_with", []):
            if o["type"] == "same_figures" and o["file"] in agg_used and n < o["file"]:
                warnings.append(f"{n} and {o['file']} are both used and share figures "
                                f"({', '.join(f'{a}={b}' for a, b in o['columns'])}); totals may double count")
    return {"use": use, "excluded": excluded, "warnings": warnings, "opening_cash": opening_cash}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Assign a data role to every input file")
    ap.add_argument("--input", default="input")
    ap.add_argument("--output", default="output/data")
    args = ap.parse_args(argv)
    doc = assign_roles(Path(args.input), Path(args.output))
    for e in doc["files"]:
        print(f"{e['file']:<28} {e['role']:<14} conf {e['confidence']:.2f}  grain {e['grain'] or '-':<8} "
              f"time {e['time_key'] or '-':<14} id {e['id_column'] or '-'}")
    if doc["relationships"]:
        print("\nRelationships:")
        for r in doc["relationships"]:
            print(f"  - {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
