"""Data-quality score from evidence: how many summary figures the ledger reproduces.

Every money figure in a summary file (AGGREGATE / BALANCE role: monthly revenue, expense or cash summaries) is
compared, cell by cell (column x period), with figures rebuilt from the clean ledger and the invoice / bill
documents: sums by category, sub-category, standard category, payment method, every combination of classes,
all money in / out, net cash flow, opening and closing cash, and documents issued (by type and in total).
For each summary column the rebuilt series that matches the most cells is used; a cell is reproduced when it
agrees within 1% (or 1 currency unit).

  reproduced share     = reproduced cells / cells checked
  unclassified share   = money in rows classified by direction alone (no category rule) / all money
  component difference = a summary row whose total is reproduced while one of its parts is not
                         (the totals agree but the breakdown differs from the ledger's)

  score = 100 - 50 x (1 - reproduced share) - 30 x unclassified share - 2 x component differences (max 10)
              - 100 x (1 - valid rows / loaded rows)

Without summary files the reproduced share is not measured and not penalised. All arithmetic is here."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classification import NON_FLOW
from .data_roles import _FREQ, TOLERANCE, Source, TableCtx, discover_sources

ABS_TOL = 1.0
MAX_LISTED = 200          # unreproduced figures kept in the JSON


def _to_grain(s: pd.Series, freq: str, balance: str | None = None) -> pd.Series:
    """Monthly series -> the summary's grain (sum for flows; first / last month for balances)."""
    if freq == "M":
        return s
    g = s.groupby(s.index.asfreq(freq))
    return g.first() if balance == "opening" else g.last() if balance == "closing" else g.sum()


def ledger_series(tx: pd.DataFrame, months: pd.PeriodIndex, opening_cash: float | None,
                  documents: dict[str, Any] | None, doc_frames: dict[str, pd.DataFrame] | None
                  ) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """(flow series, balance series), monthly over the reporting period, rebuilt from structured data."""
    flows: dict[str, pd.Series] = {}
    t = tx[~tx["flow"].isin(NON_FLOW)].copy()
    t["p"] = pd.PeriodIndex(t["month"].astype(str), freq="M")

    def add(name: str, part: pd.DataFrame, sign: int = 1) -> None:
        flows[name] = (part.groupby("p")["amount"].sum() * sign).reindex(months, fill_value=0.0)

    for d_name, part, sign in (("in", t[t["amount"] > 0], 1), ("out", t[t["amount"] < 0], -1)):
        add(f"all money {d_name}", part, sign)
        for field in ("category", "sub_category", "std_category", "payment_method"):
            if field not in part:
                continue
            for val, h in part.groupby(field):
                if str(val).strip():
                    add(f"{field} = '{val}' (money {d_name})", h, sign)
        classes = sorted(part["flow"].unique())
        for k in range(1, len(classes) + 1):
            for combo in itertools.combinations(classes, k):
                add(f"classes {' + '.join(combo)} (money {d_name})", part[part["flow"].isin(combo)], sign)
    net = t.groupby("p")["amount"].sum().reindex(months, fill_value=0.0)
    flows["net cash flow"] = net
    balances: dict[str, pd.Series] = {}
    if opening_cash is not None:
        closing = opening_cash + net.cumsum()
        balances["closing cash (opening cash + net flows)"] = closing
        balances["opening cash (closing cash of the month before)"] = closing - net
    for kind, frame in (doc_frames or {}).items():
        issued = frame.assign(p=frame["doc_date"].dt.to_period("M"))
        issued = issued[issued["p"].isin(months)]
        flows[f"{kind} documents issued"] = issued.groupby("p")["amount"].sum().reindex(months, fill_value=0.0)
        for typ, h in issued.groupby("doc_type"):
            if str(typ).strip():
                flows[f"{kind} documents issued, type '{typ}'"] = (h.groupby("p")["amount"].sum()
                                                                   .reindex(months, fill_value=0.0))
    for kind in ("receivables", "payables"):
        a = (documents or {}).get(kind)
        if a:
            s = pd.Series({pd.Period(m["month"], freq="M"): m["accrual"] for m in a["monthly"]})
            flows[f"accrual {'revenue' if kind == 'receivables' else 'expenses'} (documents + undocumented)"] = \
                s.reindex(months, fill_value=0.0)
            o = pd.Series({pd.Period(m["month"], freq="M"): m["outstanding_end"] for m in a["monthly"]})
            balances[f"{kind} outstanding at month end"] = o.reindex(months, fill_value=0.0)
    pnl = (documents or {}).get("pnl")
    if pnl:                                 # the profit and loss rebuilt from all files, excluding sales tax
        rev, exp = (pd.Series({pd.Period(m["month"], freq="M"): m[k] for m in pnl["monthly"]}).reindex(months)
                    for k in ("revenue", "expenses"))
        flows["P&L revenue (all files, before tax)"] = rev
        flows["P&L operating expenses"] = exp
        flows["P&L operating profit"] = rev - exp
        cg = pnl.get("cost_of_goods")
        if cg:
            cogs = pd.Series({pd.Period(m["month"], freq="M"): m["cogs"] for m in cg["monthly"]}).reindex(months)
            flows["P&L cost of goods sold"] = cogs
            flows["P&L gross profit"] = rev - cogs
            flows["P&L expenses other than cost of goods"] = exp - cogs
    return flows, balances


def _match(a: pd.Series, t: pd.Series) -> pd.Series:
    tv = t.reindex(a.index, fill_value=0.0)
    tol = np.maximum(TOLERANCE * np.maximum(a.abs(), tv.abs()), ABS_TOL)
    return (a - tv).abs() <= tol


def reconcile(input_dir: Path, roles: dict[str, Any], profiles: dict[str, Any], tx: pd.DataFrame,
              months: pd.PeriodIndex, opening_cash: float | None, documents: dict[str, Any] | None = None,
              doc_frames: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    """Cell-level reproduction of every summary file's money figures."""
    flows, balances = ledger_series(tx, months, opening_cash, documents, doc_frames)
    sources = {s.name: s for s in discover_sources(Path(input_dir))}
    files, unreproduced, component_diffs = [], [], []
    checked = reproduced = 0
    for e in roles["files"]:
        if e["role"] not in ("AGGREGATE", "BALANCE") or e.get("grain") in (None, "event"):
            continue
        prof = profiles.get(e["file"])
        src = sources.get(e["file"])
        if not prof or not src or not prof.get("semantics", {}).get("amount_columns"):
            continue
        freq = _FREQ.get(e["grain"])
        if freq not in ("M", "Q", "Y"):
            files.append({"file": e["file"], "status": f"not checked (grain '{e['grain']}')"})
            continue
        ctx = TableCtx(src, prof, grain=e["grain"])
        try:
            table = ctx.period_table()
        except Exception as exc:  # unreadable summary: report, do not stop the run
            files.append({"file": e["file"], "status": f"not checked ({exc})"})
            continue
        periods = sorted({m.asfreq(freq) for m in months})
        table = table[table.index.isin(periods)]
        if table.empty:
            files.append({"file": e["file"], "status": "no periods inside the reporting period"})
            continue
        bal_cols = set(prof["semantics"].get("balance_columns", []))
        cols_out, col_ok = [], {}
        for col in table.columns:
            a = table[col].dropna().astype(float)
            if a.empty:
                continue
            kind = ("opening" if "open" in col.lower() else "closing") if col in bal_cols else None
            pool = ({k: v for k, v in balances.items() if (kind == "opening") == k.startswith("opening")}
                    if kind else flows)
            best = (None, pd.Series(False, index=a.index), None, 1)
            for name, s in pool.items():
                t = _to_grain(s, freq, kind)
                for sign in (1, -1):
                    ok = _match(a, sign * t)
                    if ok.sum() > best[1].sum():
                        best = (name, ok, t, sign)
                if best[1].all():
                    break
            name, ok, t, sign = best
            col_ok[col] = ok
            checked += len(a)
            reproduced += int(ok.sum())
            cols_out.append({"column": col, "cells": int(len(a)), "reproduced": int(ok.sum()),
                             "matched_by": (name + (" (sign flipped)" if sign == -1 else "")) if name else None})
            for p in a.index[~ok]:
                unreproduced.append({"file": e["file"], "column": col, "period": str(p),
                                     "summary_value": round(float(a[p]), 2),
                                     "ledger_value": round(float(sign * t.get(p, 0.0)), 2) if t is not None else None,
                                     "closest_ledger_figure": name or "none"})
        for ident in prof.get("row_identities", []):
            total = ident["column"]
            parts = [term for term, _ in ident["terms"]]
            if total not in col_ok or not all(p_ in col_ok for p_ in parts):
                continue
            for p in col_ok[total].index:
                if col_ok[total].get(p, False) and not all(col_ok[p_].get(p, True) for p_ in parts):
                    component_diffs.append({"file": e["file"], "period": str(p), "total": total,
                                            "parts_not_reproduced": [p_ for p_ in parts
                                                                     if not col_ok[p_].get(p, True)]})
        n_cells = sum(c["cells"] for c in cols_out)
        n_ok = sum(c["reproduced"] for c in cols_out)
        files.append({"file": e["file"], "status": "checked", "cells": n_cells, "reproduced": n_ok,
                      "share": round(n_ok / n_cells, 4) if n_cells else None, "columns": cols_out})
    return {"files": files, "figures_checked": checked, "figures_reproduced": reproduced,
            "reproduced_share": round(reproduced / checked, 4) if checked else None,
            "unreproduced": unreproduced[:MAX_LISTED], "unreproduced_count": len(unreproduced),
            "component_differences": component_diffs, "component_difference_count": len(component_diffs)}


def quality_score(rec: dict[str, Any], tx: pd.DataFrame, rows_loaded: int, rows_valid: int) -> dict[str, Any]:
    """Score 0-100 from the evidence; returns the components and the formula."""
    money = tx.loc[~tx["flow"].isin(NON_FLOW), ["amount", "classified_by"]]
    total = float(money["amount"].abs().sum())
    fallback = money[money["classified_by"] == "direction-fallback"]
    unclassified_share = float(fallback["amount"].abs().sum()) / total if total else 0.0
    unclassified_rows = int(len(fallback))
    valid_share = rows_valid / rows_loaded if rows_loaded else 0.0
    rs = rec["reproduced_share"]
    penalties = {
        "summary figures not reproduced": 50 * (1 - rs) if rs is not None else 0.0,
        "unclassified money": 30 * unclassified_share,
        "component differences": 2 * min(rec["component_difference_count"], 10),
        "rows rejected in validation": 100 * (1 - valid_share),
    }
    score = int(max(0, min(100, round(100 - sum(penalties.values())))))
    return {"score": score,
            "components": {"summary_figures_checked": rec["figures_checked"],
                           "summary_figures_reproduced": rec["figures_reproduced"],
                           "reproduced_share": rs,
                           "unclassified_share_of_money": round(unclassified_share, 4),
                           "unclassified_rows": unclassified_rows,
                           "component_differences": rec["component_difference_count"],
                           "valid_row_share": round(valid_share, 4)},
            "penalties": {k: round(v, 2) for k, v in penalties.items()},
            "formula": "100 - 50 x (1 - share of summary figures reproduced) - 30 x (share of money classified by "
                       "direction only) - 2 x (component differences, max 10) - 100 x (1 - valid rows / loaded "
                       "rows)" + ("" if rs is not None else "; no summary files, so reproduction is not scored"),
            "reconciliation": rec}


def load_profiles(data_dir: Path) -> dict[str, Any]:
    path = Path(data_dir) / "data_profile.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("files", {})


__all__ = ["reconcile", "quality_score", "ledger_series", "load_profiles"]
