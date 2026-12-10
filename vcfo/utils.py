"""Shared helpers: number formatting, safe math, JSON conversion, markdown tables."""
from __future__ import annotations

import datetime as _dt
import json
import math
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


def fmt_money(x: float | None, symbol: str = "$", decimals: int = 0) -> str:
    if is_missing(x):
        return "n/a"
    x = float(x)
    body = f"{abs(x):,.{decimals}f}"
    return f"-{symbol}{body}" if x < 0 and round(abs(x), decimals) != 0 else f"{symbol}{body}"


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


def month_label(p: Any) -> str:
    """'2025-03' -> 'Mar 2025'."""
    try:
        return pd.Period(str(p), freq="M").strftime("%b %Y")
    except Exception:  # noqa: BLE001
        return str(p)
