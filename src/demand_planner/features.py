"""Feature engineering that only uses information available before day t.

Every demand-derived feature is built from ``units`` shifted by at least one
day within its own series. Calendar fields, the planned promotion flag and the
planned closure flag for day t are known in advance and are used as they are.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["location", "item"]
LAGS = [1, 2, 3, 7, 14, 21, 28]
CATEGORICAL = ["item_code", "location_code", "dow"]
MIN_HISTORY = max(LAGS)


def add_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Integer codes from sorted labels (no target information involved)."""
    df = df.copy()
    df["item_code"] = df["item"].astype("category").cat.codes.astype(int)
    df["location_code"] = df["location"].astype("category").cat.codes.astype(int)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` (sorted by series and date) with feature columns added.

    Expected columns: date, location, item, units, promo, closed.
    The first ``MIN_HISTORY`` days of each series have missing lag values.
    """
    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)
    df = add_codes(df)
    g = df.groupby(KEYS, sort=False)["units"]
    for k in LAGS:
        df[f"lag_{k}"] = g.shift(k)
    past = g.shift(1)  # everything below is computed on values up to t-1
    pg = past.groupby([df[k] for k in KEYS], sort=False)
    df["roll_mean_7"] = pg.transform(lambda s: s.rolling(7, min_periods=7).mean())
    df["roll_mean_28"] = pg.transform(lambda s: s.rolling(28, min_periods=28).mean())
    df["roll_std_28"] = pg.transform(lambda s: s.rolling(28, min_periods=28).std())
    df["roll_max_28"] = pg.transform(lambda s: s.rolling(28, min_periods=28).max())
    df["nonzero_share_28"] = pg.transform(lambda s: (s > 0).astype(float).where(s.notna()).rolling(28, min_periods=28).mean())
    df["ewm_14"] = pg.transform(lambda s: s.ewm(halflife=14, min_periods=7).mean())
    df["expanding_mean"] = pg.transform(lambda s: s.expanding(min_periods=7).mean())
    df["wd_mean_4"] = df[["lag_7", "lag_14", "lag_21", "lag_28"]].mean(axis=1, skipna=False)
    # calendar (known in advance)
    d = df["date"].dt
    df["dow"] = d.day_of_week
    df["month"] = d.month
    df["day"] = d.day
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["doy_sin"] = np.sin(2 * np.pi * d.day_of_year / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * d.day_of_year / 365.25)
    # planned promotions (known in advance) and promotion context of the lagged values
    pgp = df.groupby(KEYS, sort=False)["promo"]
    df["promo_lag_7"] = pgp.shift(7)
    df["promo_share_28"] = pgp.shift(1).groupby([df[k] for k in KEYS], sort=False).transform(
        lambda s: s.rolling(28, min_periods=28).mean()
    )
    # planned closures: how many of the previous 7 days the business was open
    cg = df.groupby(KEYS, sort=False)["closed"]
    df["open_days_7"] = 7 - cg.shift(1).groupby([df[k] for k in KEYS], sort=False).transform(
        lambda s: s.rolling(7, min_periods=7).sum()
    )
    df["closed_lag_7"] = cg.shift(7)
    return df


FEATURES = (
    [f"lag_{k}" for k in LAGS]
    + ["roll_mean_7", "roll_mean_28", "roll_std_28", "roll_max_28", "nonzero_share_28", "ewm_14", "expanding_mean", "wd_mean_4"]
    + ["dow", "month", "day", "is_weekend", "doy_sin", "doy_cos"]
    + ["promo", "promo_lag_7", "promo_share_28", "open_days_7", "closed_lag_7"]
    + ["item_code", "location_code"]
)


def model_rows(feat: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for fitting and scoring: open days with full lag history."""
    ok = feat[FEATURES].notna().all(axis=1) & (feat["closed"] == 0)
    return feat[ok]
