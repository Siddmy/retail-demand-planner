"""Rule-based baselines. All read lagged feature columns, so they use the past only."""
from __future__ import annotations

import numpy as np
import pandas as pd

BASELINES = ["same_weekday_last_week", "weekday_mean_4w", "ewma_14"]


def predict(feat: pd.DataFrame, name: str) -> np.ndarray:
    if name == "same_weekday_last_week":
        return feat["lag_7"].to_numpy(float)
    if name == "weekday_mean_4w":
        return feat["wd_mean_4"].to_numpy(float)
    if name == "ewma_14":
        return feat["ewm_14"].to_numpy(float)
    raise KeyError(name)
