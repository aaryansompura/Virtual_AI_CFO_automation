"""Reusable statistical helpers (all arithmetic happens here, in numpy/pandas)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import r2, safe_div


def trend_stats(series: pd.Series) -> dict:
    """Describe the trend of a monthly series.

    slope_per_month  ordinary least squares slope (currency per month)
    r_squared        share of variance explained by the straight line (0-1)
    cmgr             compound monthly growth rate between the average of the first k and last k months
    recent_change    last-3-month average vs the 3 months before it
    """
    y = np.asarray(series, dtype=float)
    n = len(y)
    out = {"months": n, "mean": r2(y.mean()) if n else None, "slope_per_month": None, "r_squared": None,
           "cmgr": None, "recent_change": None, "direction": "insufficient data"}
    if n < 2:
        return out
    x = np.arange(n)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    ss_res = float(((y - fitted) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out["slope_per_month"] = r2(slope)
    out["r_squared"] = r2(1 - ss_res / ss_tot, 3) if ss_tot > 0 else None
    k = min(3, max(1, n // 2))
    first, last = y[:k].mean(), y[-k:].mean()
    periods = n - k
    if first > 0 and last > 0 and periods > 0:
        out["cmgr"] = r2((last / first) ** (1 / periods) - 1, 4)
    if n >= 6:
        out["recent_change"] = r2(safe_div(y[-3:].mean() - y[-6:-3].mean(), abs(y[-6:-3].mean())), 4)
    out["same_period_last_year"] = same_period_last_year(series)
    rel = safe_div(slope, abs(y.mean())) or 0.0
    out["direction"] = "increasing" if rel > 0.01 else "decreasing" if rel < -0.01 else "flat"
    out["slope_relative_to_mean"] = r2(rel, 4)
    return out


def below_usual(x: np.ndarray, rest: np.ndarray, total: np.ndarray, share: float) -> tuple[np.ndarray, np.ndarray]:
    """(median of the previous 3 months, whether the month is `share` below it when the rest is not)."""
    usual, below = np.zeros(len(x)), np.zeros(len(x), dtype=bool)
    for k in range(3, len(x)):
        usual[k] = float(np.median(x[k - 3:k]))
        rest_usual = float(np.median(rest[k - 3:k]))
        # too small to matter, or nothing to compare with
        if usual[k] < 0.02 * float(np.median(total[k - 3:k])) or usual[k] <= 0 or rest_usual <= 0:
            continue
        level, others = x[k] / usual[k], rest[k] / rest_usual
        below[k] = level <= 1 - share and level <= others * (1 - share)
    return usual, below


def robust_z(values: np.ndarray) -> np.ndarray:
    """Modified z-score (Iglewicz & Hoaglin): 0.6745 * (x - median) / MAD. Robust to the outliers it hunts."""
    v = np.asarray(values, dtype=float)
    med = np.median(v)
    mad = np.median(np.abs(v - med))
    if mad > 0:
        return 0.6745 * (v - med) / mad
    mean_ad = np.mean(np.abs(v - med))
    if mean_ad > 0:
        return (v - med) / (1.253314 * mean_ad)
    return np.zeros_like(v)


def robust_z_against(value: float, reference: np.ndarray, min_rel_spread: float = 0.0) -> float:
    """Robust z-score of one value against a reference sample (e.g. the same payee's earlier amounts):
    (value - median) / spread, where spread = the larger of the robust spread (1.4826 x MAD, or 1.2533 x mean
    absolute deviation when the MAD is 0) and min_rel_spread x |median|. With min_rel_spread > 0 a flat or nearly
    flat history cannot make a small change look extreme. Returns +/-inf only when the spread is still 0."""
    ref = np.asarray(reference, dtype=float)
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med)))
    spread = 1.482602 * mad if mad > 0 else 1.253314 * float(np.mean(np.abs(ref - med)))
    spread = max(spread, min_rel_spread * abs(med))
    if spread > 0:
        return (value - med) / spread
    return 0.0 if value == med else float(np.sign(value - med)) * float("inf")


def same_period_last_year(series: pd.Series, window: int = 3) -> dict | None:
    """The last `window` months against the same months a year earlier, and the change those months made last year on
    the months before them. None without 12 + window months; the change is None without 12 + 2 x window."""
    y = np.asarray(series, dtype=float)
    if len(y) < 12 + window:
        return None
    now, then = float(y[-window:].mean()), float(y[-12 - window:-12].mean())
    if then <= 0:
        return None
    before = float(y[-12 - 2 * window:-12 - window].mean()) if len(y) >= 12 + 2 * window else 0.0
    return {"average": r2(then), "change": r2(now / then - 1, 4),
            "change_last_year": r2(then / before - 1, 4) if before > 0 else None}


def is_seasonal(change: float | None, last_year: dict | None, share: float = 0.5) -> bool:
    """The same months last year moved the same way, at least `share` as much."""
    ly = (last_year or {}).get("change_last_year")
    return bool(change and ly is not None and ly / change >= share)


def coefficient_of_variation(series: pd.Series) -> float | None:
    y = np.asarray(series, dtype=float)
    if len(y) < 2 or y.mean() == 0:
        return None
    return float(y.std(ddof=1) / abs(y.mean()))


def herfindahl(shares: pd.Series) -> float:
    """Herfindahl-Hirschman index of concentration on 0-1 scale (1 = single source)."""
    s = np.asarray(shares, dtype=float)
    return float((s ** 2).sum())


def last_vs_prior(series: pd.Series, window: int = 3) -> tuple[float | None, float | None, float | None]:
    """(recent average, prior average, relative change) for the last `window` months vs the window before."""
    y = np.asarray(series, dtype=float)
    if len(y) < 2 * window:
        return (float(y[-window:].mean()) if len(y) else None, None, None)
    recent, prior = y[-window:].mean(), y[-2 * window:-window].mean()
    return float(recent), float(prior), safe_div(recent - prior, abs(prior))
