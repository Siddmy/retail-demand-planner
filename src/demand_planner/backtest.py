"""Chronological splits: expanding-window CV folds followed by a frozen test period."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Fold:
    """Train on dates < ``start``; evaluate on ``start`` <= date <= ``end``."""

    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    calib_start: pd.Timestamp  # calibration window is [calib_start, start)


@dataclass(frozen=True)
class Splits:
    cv: list[Fold]
    test: list[Fold]

    @property
    def test_start(self) -> pd.Timestamp:
        return self.test[0].start


def make_splits(last_date, test_days: int, block_days: int, cv_folds: int, cv_fold_days: int, calib_days: int) -> Splits:
    """Build folds backwards from the last date.

    The final ``test_days`` are split into consecutive blocks (forecast origins)
    and are never used for tuning. The ``cv_folds`` validation folds sit
    immediately before the test period.
    """
    if test_days % block_days:
        raise ValueError("test_days must be a multiple of block_days")
    if min(test_days, block_days, cv_folds, cv_fold_days, calib_days) <= 0:
        raise ValueError("all split sizes must be positive")
    last = pd.Timestamp(last_date).normalize()
    day = pd.Timedelta(days=1)
    test_start = last - (test_days - 1) * day
    test = []
    for i in range(test_days // block_days):
        s = test_start + i * block_days * day
        test.append(Fold(f"test_{i + 1}", s, s + (block_days - 1) * day, s - calib_days * day))
    cv = []
    for i in range(cv_folds):
        s = test_start - (cv_folds - i) * cv_fold_days * day
        cv.append(Fold(f"cv_{i + 1}", s, s + (cv_fold_days - 1) * day, s - calib_days * day))
    return Splits(cv=cv, test=test)


def split_frame(df: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train rows strictly before the fold, rows inside the fold)."""
    return df[df["date"] < fold.start], df[(df["date"] >= fold.start) & (df["date"] <= fold.end)]


def calibration_frames(df: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train rows before the calibration window, calibration rows before the fold)."""
    return df[df["date"] < fold.calib_start], df[(df["date"] >= fold.calib_start) & (df["date"] < fold.start)]
