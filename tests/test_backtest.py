import pandas as pd
import pytest

from demand_planner.backtest import calibration_frames, make_splits, split_frame
from demand_planner.features import model_rows


@pytest.fixture()
def splits():
    return make_splits("2025-12-31", test_days=84, block_days=28, cv_folds=4, cv_fold_days=28, calib_days=56)


def test_fold_counts_and_lengths(splits):
    assert len(splits.test) == 3 and len(splits.cv) == 4
    for f in splits.cv + splits.test:
        assert (f.end - f.start).days == 27


def test_test_period_is_the_final_days(splits):
    assert splits.test[-1].end == pd.Timestamp("2025-12-31")
    assert splits.test_start == pd.Timestamp("2025-12-31") - pd.Timedelta(days=83)


def test_folds_are_ordered_and_do_not_overlap(splits):
    folds = splits.cv + splits.test
    for a, b in zip(folds, folds[1:]):
        assert a.end < b.start


def test_cv_folds_end_before_test_starts(splits):
    assert max(f.end for f in splits.cv) < splits.test_start


def test_calibration_window_precedes_each_fold(splits):
    for f in splits.cv + splits.test:
        assert f.calib_start < f.start
        assert (f.start - f.calib_start).days == 56


def test_train_max_date_before_test_min_date(feat_small):
    rows = model_rows(feat_small)
    sp = make_splits(rows["date"].max(), 56, 28, 2, 28, 28)
    for f in sp.cv + sp.test:
        train, test = split_frame(rows, f)
        assert len(train) and len(test)
        assert train["date"].max() < test["date"].min()
        cal_train, cal = calibration_frames(rows, f)
        assert cal_train["date"].max() < cal["date"].min()
        assert cal["date"].max() < test["date"].min()


def test_invalid_split_sizes_raise():
    with pytest.raises(ValueError):
        make_splits("2025-12-31", 80, 28, 4, 28, 56)
    with pytest.raises(ValueError):
        make_splits("2025-12-31", 84, 28, 0, 28, 56)
