"""Leakage tests: a feature row for day t must not depend on the target at t or later."""
import numpy as np
import pandas as pd
import pytest

from demand_planner import baselines
from demand_planner.features import FEATURES, LAGS, MIN_HISTORY, build_features, model_rows


def test_lag_columns_match_manual_shift(synth_small, feat_small):
    one = feat_small[(feat_small["location"] == "S01_Downtown") & (feat_small["item"] == "milk_1l")].reset_index(drop=True)
    for k in LAGS:
        expected = one["units"].shift(k)
        pd.testing.assert_series_equal(one[f"lag_{k}"], expected, check_names=False, check_dtype=False)


def test_rolling_mean_uses_previous_days_only(feat_small):
    one = feat_small[(feat_small["location"] == "S04_Outlet") & (feat_small["item"] == "sunscreen")].reset_index(drop=True)
    i = 60
    assert one.loc[i, "roll_mean_7"] == pytest.approx(one.loc[i - 7 : i - 1, "units"].mean())
    assert one.loc[i, "roll_mean_28"] == pytest.approx(one.loc[i - 28 : i - 1, "units"].mean())
    assert one.loc[i, "wd_mean_4"] == pytest.approx(one.loc[[i - 7, i - 14, i - 21, i - 28], "units"].mean())


@pytest.mark.parametrize("cut_offset", [0, 1, 25])
def test_features_unchanged_when_target_at_t_or_later_is_altered(synth_small, feat_small, cut_offset):
    cut = synth_small["date"].min() + pd.Timedelta(days=100 + cut_offset)
    altered = synth_small.copy()
    mask = altered["date"] >= cut
    altered.loc[mask, "units"] = altered.loc[mask, "units"] * 7 + 1000
    feat_alt = build_features(altered)
    upto = feat_small["date"] <= cut  # includes day t == cut itself
    pd.testing.assert_frame_equal(feat_small.loc[upto, FEATURES], feat_alt.loc[upto, FEATURES])
    # sanity: the change does reach features after the cut, so the test can fail
    after = feat_small["date"] == cut + pd.Timedelta(days=1)
    assert not np.allclose(feat_small.loc[after, "lag_1"], feat_alt.loc[after, "lag_1"])


def test_features_do_not_cross_series(synth_small, feat_small):
    altered = synth_small.copy()
    mask = (altered["location"] == "S01_Downtown") & (altered["item"] == "milk_1l")
    altered.loc[mask, "units"] += 500
    feat_alt = build_features(altered)
    other = ~((feat_small["location"] == "S01_Downtown") & (feat_small["item"] == "milk_1l"))
    pd.testing.assert_frame_equal(feat_small.loc[other, FEATURES], feat_alt.loc[other, FEATURES])


def test_first_days_have_no_complete_history(feat_small):
    rows = model_rows(feat_small)
    first = feat_small["date"].min()
    assert rows["date"].min() == first + pd.Timedelta(days=MIN_HISTORY)
    assert not rows[FEATURES].isna().any().any()


def test_closed_days_are_not_model_rows(synth_small):
    df = synth_small.copy()
    closed_day = df["date"].min() + pd.Timedelta(days=90)
    df.loc[df["date"] == closed_day, ["closed", "units"]] = [1, 0]
    rows = model_rows(build_features(df))
    assert closed_day not in set(rows["date"])


def test_baselines_read_only_lagged_columns(feat_small):
    rows = model_rows(feat_small)
    np.testing.assert_array_equal(baselines.predict(rows, "same_weekday_last_week"), rows["lag_7"].to_numpy(float))
    np.testing.assert_allclose(baselines.predict(rows, "weekday_mean_4w"), rows[["lag_7", "lag_14", "lag_21", "lag_28"]].mean(axis=1))
    with pytest.raises(KeyError):
        baselines.predict(rows, "tomorrow")


def test_target_is_not_a_feature():
    assert "units" not in FEATURES and "mu" not in FEATURES
