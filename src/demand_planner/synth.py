"""Seeded synthetic daily demand for several stores and products.

In this simulator there are no stockouts: recorded sales equal demand.
Promotions are scheduled up front (a planning calendar), so the promo flag
for a future day is legitimately known when the forecast is made.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STORES = {"S01_Downtown": 1.30, "S02_Suburb": 1.00, "S03_Station": 0.80, "S04_Outlet": 0.55}
# item: (base daily units, weekend factor, annual amplitude, peak day of year, promo lift, yearly trend, NB dispersion)
ITEMS = {
    "milk_1l": (60.0, 1.10, 0.05, 15, 1.25, 0.02, 40.0),
    "bread_loaf": (45.0, 1.25, 0.05, 330, 1.30, 0.00, 30.0),
    "coffee_250g": (18.0, 1.15, 0.20, 5, 1.80, 0.10, 12.0),
    "ice_cream_tub": (14.0, 1.40, 0.70, 200, 1.60, 0.05, 8.0),
    "sunscreen": (5.0, 1.30, 0.90, 190, 1.50, 0.00, 4.0),
    "batteries_aa": (3.0, 1.05, 0.30, 350, 2.20, -0.08, 3.0),
}
WEEKDAY_SHAPE = np.array([0.90, 0.88, 0.92, 1.00, 1.15, 1.0, 1.0])  # Mon..Sun, weekend scaled per item


def promo_calendar(rng: np.random.Generator, n_days: int) -> np.ndarray:
    """Planned promotion windows: 3-7 days long, roughly every 5-9 weeks."""
    flag = np.zeros(n_days, dtype=int)
    day = int(rng.integers(10, 40))
    while day < n_days:
        length = int(rng.integers(3, 8))
        flag[day : day + length] = 1
        day += length + int(rng.integers(35, 64))
    return flag


def generate(seed: int = 42, start: str = "2024-01-01", n_days: int = 731) -> pd.DataFrame:
    """Return long daily data with the true mean (``mu``) kept for diagnostics."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    dow = dates.day_of_week.to_numpy()
    doy = dates.day_of_year.to_numpy()
    t_years = np.arange(n_days) / 365.25
    frames = []
    for store, scale in STORES.items():
        for item, (base, weekend, amp, peak, lift, trend, disp) in ITEMS.items():
            wd = WEEKDAY_SHAPE.copy()
            wd[5:] = weekend
            season = 1.0 + amp * np.cos(2 * np.pi * (doy - peak) / 365.25)
            promo = promo_calendar(rng, n_days)
            mu = base * scale * wd[dow] * season * (1.0 + trend * t_years) * np.where(promo == 1, lift, 1.0)
            mu = np.clip(mu, 0.05, None)
            # negative binomial with mean mu and variance mu + mu^2 / disp
            units = rng.negative_binomial(disp, disp / (disp + mu))
            frames.append(
                pd.DataFrame(
                    {"date": dates, "location": store, "item": item, "units": units, "promo": promo, "closed": 0, "mu": mu}
                )
            )
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic demand data set")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/processed/synthetic_daily.csv")
    args = ap.parse_args()
    df = generate(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns="mu").to_csv(out, index=False, date_format="%Y-%m-%d")
    df[["date", "location", "item", "mu"]].assign(mu=df["mu"].round(4)).to_csv(out.with_name("synthetic_truth.csv"), index=False, date_format="%Y-%m-%d")
    print(f"wrote {len(df)} rows, {df.groupby(['location', 'item']).ngroups} series to {out}")


if __name__ == "__main__":
    main()
