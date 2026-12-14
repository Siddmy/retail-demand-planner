"""Split-conformal style quantiles from past forecast errors.

Scores are scaled residuals ``(actual - forecast) / scale(forecast)`` taken on a
calibration window that ends before the period being forecast. A quantile of
future demand is then ``forecast + scale(forecast) * Q_tau(scores)``. Because
the score quantile absorbs any systematic offset of the point forecast, the
calibrated quantiles stay usable even when the point forecast is a median-like
(below-the-mean) estimate on skewed demand.
"""
from __future__ import annotations

import math

import numpy as np

GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


SCALES = ("sqrt", "linear")
QUANTILES = (0.1, 0.5, 0.75, 0.9)  # interval ends and the two newsvendor targets


def scale(yhat, kind: str = "sqrt") -> np.ndarray:
    """Spread of the error as a function of the forecast.

    ``sqrt``   - Poisson-like: grows with the square root of the forecast.
    ``linear`` - multiplicative errors: grows in proportion to the forecast.
    """
    base = np.clip(np.asarray(yhat, float), 0, None) + 1.0
    if kind == "sqrt":
        return np.sqrt(base)
    if kind == "linear":
        return base
    raise KeyError(kind)


def scores(y, yhat, kind: str = "sqrt") -> np.ndarray:
    return (np.asarray(y, float) - np.asarray(yhat, float)) / scale(yhat, kind)


def score_quantile(sorted_scores: np.ndarray, tau: float) -> float:
    """Finite-sample conformal quantile: conservative on both tails."""
    n = len(sorted_scores)
    if n == 0:
        raise ValueError("no calibration scores")
    if tau >= 0.5:
        k = min(n, math.ceil((n + 1) * tau))
    else:
        k = max(1, math.floor((n + 1) * tau))
    return float(sorted_scores[k - 1])


def score_grid(calib_scores) -> list[float]:
    """Score quantiles on a 1%..99% grid; small enough to store and serve."""
    s = np.sort(np.asarray(calib_scores, float))
    return [score_quantile(s, float(t)) for t in GRID]


def grid_lookup(grid: list[float], tau: float) -> float:
    """Score quantile for ``tau`` from a stored grid (nearest 1% level, clipped)."""
    idx = int(round(min(max(tau, 0.01), 0.99) * 100)) - 1
    return float(grid[idx])


def quantile_forecast(yhat, score_q: float, kind: str = "sqrt") -> np.ndarray:
    yhat = np.asarray(yhat, float)
    return np.clip(yhat + scale(yhat, kind) * score_q, 0, None)


def pinball(y, q, tau: float) -> float:
    """Summed pinball (quantile) loss of quantile forecast ``q`` at level ``tau``."""
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.maximum(tau * d, (tau - 1) * d).sum())


def quantile_loss(y, yhat, cal_y, cal_yhat, kind: str, taus=QUANTILES) -> float:
    """Mean pinball loss over ``taus`` divided by total units, quantiles calibrated on (cal_y, cal_yhat).

    At tau = 0.5 this is half the WAPE of the calibrated median, so the number is
    on a scale comparable to WAPE while also scoring the tails used for stock targets.
    """
    grid = score_grid(scores(cal_y, cal_yhat, kind))
    total = float(np.asarray(y, float).sum())
    losses = [pinball(y, quantile_forecast(yhat, grid_lookup(grid, t), kind), t) for t in taus]
    return float(np.mean(losses) / total) if total > 0 else float("nan")
