import numpy as np
import pandas as pd

from demand_planner.synth import ITEMS, STORES, generate, promo_calendar


def test_same_seed_gives_identical_data():
    a, b = generate(seed=5, n_days=120), generate(seed=5, n_days=120)
    pd.testing.assert_frame_equal(a, b)


def test_different_seed_changes_units():
    a, b = generate(seed=5, n_days=120), generate(seed=6, n_days=120)
    assert not a["units"].equals(b["units"])


def test_shape_and_complete_calendar():
    df = generate(seed=3, n_days=90)
    assert len(df) == 90 * len(STORES) * len(ITEMS)
    counts = df.groupby(["location", "item"])["date"].nunique()
    assert (counts == 90).all()
    assert not df.duplicated(["date", "location", "item"]).any()


def test_units_are_non_negative_integers():
    df = generate(seed=3, n_days=90)
    assert (df["units"] >= 0).all()
    assert np.issubdtype(df["units"].dtype, np.integer)


def test_promotions_lift_the_true_mean():
    df = generate(seed=3, n_days=731)
    df["dow"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    # compare promo vs non-promo days inside the same series/month/weekday cell
    cell = df.groupby(["location", "item", "month", "dow", "promo"])["mu"].mean().unstack("promo").dropna()
    assert (cell[1] > cell[0]).mean() > 0.95


def test_promo_calendar_windows_are_short_and_spaced():
    flag = promo_calendar(np.random.default_rng(0), 400)
    runs = "".join(map(str, flag)).split("0")
    lengths = [len(r) for r in runs if r]
    assert lengths and max(lengths) <= 7 and min(lengths[:-1] or [3]) >= 3
    assert 0.03 < flag.mean() < 0.25
