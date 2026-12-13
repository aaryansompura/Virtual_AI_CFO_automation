"""Shared helpers: number formatting, safe math, JSON conversion, markdown tables."""
from __future__ import annotations

import datetime as _dt
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


def is_missing(x: Any) -> bool:
    if x is None:
        return True
    try:
        return bool(isinstance(x, (float, np.floating)) and (math.isnan(x) or math.isinf(x)))
    except TypeError:
        return False


def payer_name(desc: str, counterparty: str) -> str:
    """Payer / payee name from the counterparty (or the description), without references, IDs and numbers."""
    name = counterparty or desc or "Unknown"
    name = re.sub(r"(inv(oice)?|ref|#|no\.?)\s*[\w-]*\d[\w-]*", " ", name, flags=re.I)
    name = re.sub(r"\b[\w-]*\d[\w-]*\b", " ", name)
    name = re.sub(r"[-_:|/]+", " ", name)
    name = " ".join(name.split()).strip(" .,")
    # bank narrations start with the payment rail and its direction ("IMPS DR", "NEFT CR"): not part of the name
    name = re.sub(r"^(?:(?:neft|rtgs|imps|upi|ach|nach|ecs)\b\s*(?:(?:cr|dr)\b\s*)?)+", "", name, flags=re.I) or name
    return name[:60] or "Unknown"


def safe_div(a: float | None, b: float | None) -> float | None:
    """Division that returns None instead of raising or producing inf/nan."""
    if is_missing(a) or is_missing(b) or b == 0:
        return None
    return float(a) / float(b)


def r2(x: float | None, nd: int = 2) -> float | None:
    """Round for storage; keeps None for missing values."""
    if is_missing(x):
        return None
    return round(float(x), nd)


# Digit grouping for money, set once per run from the settings file (Config.number_format):
#   "western": 88,096,554   short forms K / M / B
#   "indian":  8,80,96,554  short forms L (lakh, 1e5) / Cr (crore, 1e7)
NUMBER_FORMATS = ("western", "indian")
_number_format = "western"


def set_number_format(style: str) -> None:
    global _number_format
    if style not in NUMBER_FORMATS:
        raise ValueError(f"number_format must be one of {', '.join(NUMBER_FORMATS)}")
    _number_format = style


def get_number_format() -> str:
    return _number_format


def group_digits(digits: str, style: str | None = None) -> str:
    """'88096554' -> '88,096,554' (western) or '8,80,96,554' (indian: last 3 digits, then pairs)."""
    style = style or _number_format
    if style == "indian" and len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        pairs = []
        while len(head) > 2:
            pairs.insert(0, head[-2:])
            head = head[:-2]
        return ",".join([head, *pairs, tail])
    return f"{int(digits):,}" if digits else digits


def fmt_number(x: float | None, decimals: int = 0, style: str | None = None) -> str:
    """Plain grouped number, no symbol: 1234567.5 -> '12,34,567.50' (indian, decimals=2)."""
    if is_missing(x):
        return "n/a"
    x = float(x)
    whole, _, frac = f"{abs(x):.{decimals}f}".partition(".")
    body = group_digits(whole, style) + (f".{frac}" if frac else "")
    return f"-{body}" if x < 0 and round(abs(x), decimals) != 0 else body


def fmt_money(x: float | None, symbol: str = "$", decimals: int = 0, style: str | None = None) -> str:
    if is_missing(x):
        return "n/a"
    x = float(x)
    body = fmt_number(abs(x), decimals, style)
    return f"-{symbol}{body}" if x < 0 and round(abs(x), decimals) != 0 else f"{symbol}{body}"


def fmt_money_short(x: float | None, symbol: str = "$", style: str | None = None) -> str:
    """Compact amount for headlines: indian '₹8.81 Cr', '₹17.4 L'; western '$8.81M', '$17.4K'.
    Amounts below one lakh (indian) or one thousand (western) are shown in full."""
    if is_missing(x):
        return "n/a"
    style = style or _number_format
    x = float(x)
    a = abs(x)
    if style == "indian":
        units = [(1e7, " Cr", 2), (1e5, " L", 1)]
    else:
        units = [(1e9, "B", 2), (1e6, "M", 2), (1e3, "K", 1)]
    for size, suffix, nd in units:
        if round(a / size, nd) >= 1:
            body = f"{a / size:.{nd}f}{suffix}"
            break
    else:
        return fmt_money(x, symbol, 0, style)
    return f"-{symbol}{body}" if x < 0 else f"{symbol}{body}"


def fmt_pct(x: float | None, decimals: int = 1, signed: bool = False) -> str:
    if is_missing(x):
        return "n/a"
    v = float(x) * 100
    return f"{v:+.{decimals}f}%" if signed else f"{v:.{decimals}f}%"


def fmt_months(x: float | str | None) -> str:
    x = from_json_number(x)
    if x is None:
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "not burning cash (infinite)"
    return f"{x:.1f} months"


def md_table(headers: Sequence[str], rows: Iterable[Sequence[Any]], align: str | None = None) -> str:
    """Render a GitHub-flavoured markdown table. align: string of 'l'/'r'/'c' per column."""
    headers = list(headers)
    align = align or ("l" + "r" * (len(headers) - 1))
    sep = {"l": ":---", "r": "---:", "c": ":---:"}
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join(sep.get(a, "---") for a in align) + " |"]
    for row in rows:
        cells = [str(c).replace("|", "\\|").replace("\n", " ") for c in row]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas objects into plain JSON-serialisable Python."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "Infinity" if f > 0 else "-Infinity"
        return f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Period):
        return str(obj)
    if isinstance(obj, (pd.Timestamp, _dt.datetime, _dt.date)):
        return obj.isoformat()[:10]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if obj is pd.NaT:
        return None
    return obj


def from_json_number(x: Any) -> Any:
    """Inverse of to_jsonable for infinity markers."""
    if x == "Infinity":
        return math.inf
    if x == "-Infinity":
        return -math.inf
    return x


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(data), indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def first_upper(text: str) -> str:
    """First letter in capitals, the rest untouched (str.capitalize would turn "GST" and "11.6 L" into lower case)."""
    return text[:1].upper() + text[1:]


def month_label(p: Any) -> str:
    """'2025-03' -> 'Mar 2025'."""
    try:
        return pd.Period(str(p), freq="M").strftime("%b %Y")
    except Exception:  # noqa: BLE001
        return str(p)
