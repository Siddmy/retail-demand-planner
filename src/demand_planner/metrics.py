"""Forecast accuracy metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def wape(y, yhat) -> float:
    """Weighted absolute percentage error: sum|error| / sum(actual)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = y.sum()
    return float(np.abs(y - yhat).sum() / denom) if denom > 0 else float("nan")


def mae(y, yhat) -> float:
    return float(np.abs(np.asarray(y, float) - np.asarray(yhat, float)).mean())


def bias(y, yhat) -> float:
    """Relative bias: sum(forecast - actual) / sum(actual). Positive = over-forecast."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = y.sum()
    return float((yhat - y).sum() / denom) if denom > 0 else float("nan")


def coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(((y >= np.asarray(lo, float)) & (y <= np.asarray(hi, float))).mean())


def summary(y, yhat) -> dict:
    return {"wape": wape(y, yhat), "mae": mae(y, yhat), "bias": bias(y, yhat), "n": int(len(np.asarray(y)))}


def by_segment(df: pd.DataFrame, segment: str, pred_col: str, base_col: str | None = None, lo: str | None = None, hi: str | None = None) -> list[dict]:
    """Metrics per value of ``segment``; optionally baseline WAPE and interval coverage."""
    rows = []
    for key, part in df.groupby(segment, sort=True, observed=True):
        row = {"segment": segment, "value": str(key), **summary(part["units"], part[pred_col]), "mean_units": float(part["units"].mean())}
        if base_col:
            row["baseline_wape"] = wape(part["units"], part[base_col])
        if lo and hi:
            row["coverage"] = coverage(part["units"], part[lo], part[hi])
        rows.append(row)
    return rows
