"""Small, dependency-free forecasting models with backtest-based model selection.

Candidates
  moving_average   mean of the last 3 months, held flat (robust baseline)
  linear_trend     ordinary least squares straight line
  holt_damped      Holt's linear exponential smoothing with a damped trend (phi = 0.9), parameters
                   chosen by grid search on one-step-ahead squared error
  seasonal_holt    additive month-of-year seasonality removed, Holt fitted, seasonality added back
  seasonal_naive   the same month a year earlier plus the average year-on-year change
                   (both seasonal models only when the full history has 24+ months; they then also take part
                   in the backtest, fitted on the shorter training window)

Selection: the last `holdout` months are hidden, every candidate is fitted on the rest and scored by
WAPE = sum|actual - forecast| / sum|actual|. The best scorer is refitted on all data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Z80 = 1.2816  # two-sided 80% normal interval


@dataclass
class Fit:
    model: str
    forecast: np.ndarray
    fitted: np.ndarray          # in-sample one-step fitted values (same length as y)


def _moving_average(y: np.ndarray, h: int) -> Fit:
    w = min(3, len(y))
    fitted = np.array([y[max(0, i - w):i].mean() if i > 0 else y[0] for i in range(len(y))])
    return Fit("moving_average", np.full(h, y[-w:].mean()), fitted)


def _linear(y: np.ndarray, h: int) -> Fit:
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    fc = intercept + slope * np.arange(len(y), len(y) + h)
    return Fit("linear_trend", fc, intercept + slope * x)


def _holt_run(y, alpha, beta, phi):
    level, trend = y[0], (y[min(3, len(y) - 1)] - y[0]) / max(1, min(3, len(y) - 1))
    fitted = np.empty(len(y))
    for t in range(len(y)):
        fitted[t] = level + phi * trend
        new_level = alpha * y[t] + (1 - alpha) * (level + phi * trend)
        trend = beta * (new_level - level) + (1 - beta) * phi * trend
        level = new_level
    return fitted, level, trend


def _holt(y: np.ndarray, h: int, phi: float = 0.9, name: str = "holt_damped") -> Fit:
    best = None
    for alpha in np.linspace(0.1, 0.9, 9):
        for beta in np.linspace(0.05, 0.5, 10):
            fitted, level, trend = _holt_run(y, alpha, beta, phi)
            sse = float(((y[1:] - fitted[1:]) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, fitted, level, trend)
    _, fitted, level, trend = best
    damp = np.cumsum(phi ** np.arange(1, h + 1))
    return Fit(name, level + damp * trend, fitted)


def _seasonal_indices(y: np.ndarray, start_month: int) -> np.ndarray:
    """Additive month-of-year effects from residuals around a linear trend (sum to zero)."""
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    moy = (start_month - 1 + x) % 12
    idx = np.array([resid[moy == m].mean() if (moy == m).any() else 0.0 for m in range(12)])
    return idx - idx.mean()


def _seasonal_holt(y: np.ndarray, h: int, start_month: int) -> Fit:
    s = _seasonal_indices(y, start_month)
    moy = (start_month - 1 + np.arange(len(y) + h)) % 12
    base = _holt(y - s[moy[:len(y)]], h)
    return Fit("seasonal_holt", base.forecast + s[moy[len(y):]], base.fitted + s[moy[:len(y)]])


def _seasonal_naive(y: np.ndarray, h: int) -> Fit:
    drift = float((y[12:] - y[:-12]).mean())          # average year-on-year change
    ext = list(y)
    for _ in range(h):
        ext.append(ext[-12] + drift)
    fitted = np.array([y[t - 12] + drift if t >= 12 else y[t] for t in range(len(y))])
    return Fit("seasonal_naive", np.array(ext[len(y):]), fitted)


SEASONAL_MIN_HISTORY = 24


def _candidates(y: np.ndarray, h: int, start_month: int, seasonal: bool | None = None) -> list[Fit]:
    """seasonal: include the seasonal models (default: when y itself has 24+ months). The backtest passes the
    decision made on the full history, so seasonal models are scored even though the training window is shorter."""
    seasonal = len(y) >= SEASONAL_MIN_HISTORY if seasonal is None else seasonal
    fits = [_moving_average(y, h)]
    if len(y) >= 3:
        fits.append(_linear(y, h))
    if len(y) >= 4:
        fits.append(_holt(y, h))
    if seasonal and len(y) >= 13:
        fits.append(_seasonal_holt(y, h, start_month))
        fits.append(_seasonal_naive(y, h))
    return fits


def wape(actual: np.ndarray, pred: np.ndarray) -> float | None:
    denom = np.abs(actual).sum()
    return float(np.abs(actual - pred).sum() / denom) if denom > 0 else None


def forecast_series(y, h: int, start_month: int = 1, nonneg: bool = True) -> dict:
    """Select a model by holdout backtest, refit on all data, and return forecast + 80% interval."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        raise ValueError("cannot forecast an empty series")
    holdout = min(3, n // 4) if n >= 6 else 0
    seasonal = n >= SEASONAL_MIN_HISTORY
    scores: dict[str, float | None] = {}
    if holdout:
        train, test = y[:-holdout], y[-holdout:]
        for f in _candidates(train, holdout, start_month, seasonal):
            scores[f.model] = wape(test, np.maximum(f.forecast, 0) if nonneg else f.forecast)
        valid = {k: v for k, v in scores.items() if v is not None}
        # prefer simpler models when scores are within 1 percentage point
        order = ["moving_average", "linear_trend", "holt_damped", "seasonal_naive", "seasonal_holt"]
        chosen = min(valid, key=lambda k: (round(valid[k], 2), order.index(k))) if valid else "moving_average"
    else:
        chosen = "linear_trend" if n >= 3 else "moving_average"
    fit = next(f for f in _candidates(y, h, start_month, seasonal) if f.model == chosen)

    resid = y[1:] - fit.fitted[1:] if n > 1 else np.array([0.0])
    sigma_in = float(np.sqrt(np.mean(resid ** 2))) if len(resid) else 0.0
    sigma = sigma_in
    if holdout and scores.get(chosen) is not None:
        # holdout error per month, converted to an RMSE-like scale; keep the larger (more conservative) sigma
        sigma = max(sigma_in, scores[chosen] * float(np.abs(y[-holdout:]).mean()))
    steps = np.sqrt(np.arange(1, h + 1))
    fc = np.maximum(fit.forecast, 0) if nonneg else fit.forecast
    lower = fc - Z80 * sigma * steps
    upper = fc + Z80 * sigma * steps
    if nonneg:
        lower = np.maximum(lower, 0)
    return {"model": chosen, "backtest_wape": scores.get(chosen), "all_scores": scores, "holdout_months": holdout,
            "sigma": sigma, "forecast": fc, "lower80": lower, "upper80": upper, "history_months": n,
            "seasonal_candidates": seasonal}


MODEL_NAMES = ("moving_average", "linear_trend", "holt_damped", "seasonal_holt", "seasonal_naive")
SEASONAL_MODELS = ("seasonal_holt", "seasonal_naive")


def model_names(n_history: int) -> list[str]:
    """Models that may be used with a history of n_history months (seasonal ones need 24+)."""
    return [m for m in MODEL_NAMES if m not in SEASONAL_MODELS or n_history >= SEASONAL_MIN_HISTORY]


def model_forecast(y, h: int, name: str, start_month: int = 1) -> np.ndarray | None:
    """h-month forecast of one named model fitted to y (non-negative), or None when y is too short for it."""
    y = np.asarray(y, dtype=float)
    fit = next((f for f in _candidates(y, h, start_month, True) if f.model == name), None)
    return None if fit is None else np.maximum(fit.forecast, 0)
