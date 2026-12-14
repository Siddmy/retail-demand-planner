import numpy as np
import pandas as pd
import pytest

from demand_planner import intervals, metrics, policy


def test_wape_mae_bias_hand_example():
    y, p = [10, 0, 20], [12, 1, 14]
    assert metrics.wape(y, p) == pytest.approx(9 / 30)
    assert metrics.mae(y, p) == pytest.approx(3.0)
    assert metrics.bias(y, p) == pytest.approx(-3 / 30)


def test_wape_is_nan_when_no_demand():
    assert np.isnan(metrics.wape([0, 0], [1, 2]))


def test_coverage_counts_inclusive_bounds():
    assert metrics.coverage([1, 5, 9, 12], [1, 0, 10, 0], [3, 5, 11, 20]) == pytest.approx(0.75)


def test_by_segment_matches_manual():
    df = pd.DataFrame({"units": [10, 10, 4, 6], "p": [8, 12, 4, 10], "b": [10, 10, 0, 0], "g": ["a", "a", "b", "b"]})
    out = {r["value"]: r for r in metrics.by_segment(df, "g", "p", "b")}
    assert out["a"]["wape"] == pytest.approx(0.2) and out["a"]["baseline_wape"] == 0
    assert out["b"]["wape"] == pytest.approx(0.4) and out["b"]["baseline_wape"] == pytest.approx(1.0)


@pytest.mark.parametrize("cu,co,expected", [(1, 1, 0.5), (3, 1, 0.75), (1, 3, 0.25), (9, 1, 0.9)])
def test_critical_ratio(cu, co, expected):
    assert policy.critical_ratio(cu, co) == pytest.approx(expected)


def test_critical_ratio_rejects_non_positive_costs():
    with pytest.raises(ValueError):
        policy.critical_ratio(0, 1)
    with pytest.raises(ValueError):
        policy.critical_ratio(1, -2)


def test_stock_target_and_order_quantity():
    assert policy.stock_target(12.2) == 13
    assert policy.stock_target(12.0) == 12
    assert policy.stock_target(-3.0) == 0
    assert policy.order_quantity(13, 4) == 9
    assert policy.order_quantity(13, 20) == 0
    assert policy.order_quantity(13, 4.5) == 9


def test_simulate_cost_hand_example():
    sim = policy.simulate_cost([10, 5, 8], [8, 8, 8], shortage_cost=3, overstock_cost=1)
    assert sim["shortage_units"] == 2 and sim["overstock_units"] == 3
    assert sim["total_cost"] == pytest.approx(3 * 2 + 1 * 3)
    assert sim["fill_rate"] == pytest.approx(1 - 2 / 23)
    assert sim["stockout_day_rate"] == pytest.approx(1 / 3)


def test_newsvendor_quantile_minimises_simulated_cost():
    rng = np.random.default_rng(0)
    demand = rng.poisson(20, 20000)
    cu, co = 3, 1
    best = int(np.quantile(demand, policy.critical_ratio(cu, co)))
    costs = {s: policy.simulate_cost(demand, np.full(len(demand), s), cu, co)["total_cost"] for s in range(best - 4, best + 5)}
    assert min(costs, key=costs.get) in (best, best + 1)


def test_score_quantile_is_conservative_on_both_tails():
    s = np.sort(np.arange(1, 101, dtype=float))  # 1..100
    assert intervals.score_quantile(s, 0.9) == 91  # ceil(101*0.9)=91
    assert intervals.score_quantile(s, 0.1) == 10  # floor(101*0.1)=10
    assert intervals.score_quantile(s, 0.999) == 100


def test_quantile_forecast_scales_and_floors_at_zero():
    q = intervals.quantile_forecast([0.0, 8.0], -2.0)
    assert q[0] == 0.0 and q[1] == pytest.approx(8 - 2 * 3)
    assert intervals.quantile_forecast([8.0], 1.0)[0] == pytest.approx(11.0)


def test_grid_lookup_and_monotone_grid():
    rng = np.random.default_rng(1)
    grid = intervals.score_grid(rng.normal(size=500))
    assert len(grid) == 99 and all(a <= b for a, b in zip(grid, grid[1:]))
    assert intervals.grid_lookup(grid, 0.75) == grid[74]
    assert intervals.grid_lookup(grid, 0.9999) == grid[98]


def test_calibrated_interval_covers_on_exchangeable_data():
    rng = np.random.default_rng(2)
    mu = rng.uniform(2, 60, 6000)
    y = rng.poisson(mu)
    grid = intervals.score_grid(intervals.scores(y[:3000], mu[:3000]))
    lo = intervals.quantile_forecast(mu[3000:], intervals.grid_lookup(grid, 0.1))
    hi = intervals.quantile_forecast(mu[3000:], intervals.grid_lookup(grid, 0.9))
    assert 0.77 <= metrics.coverage(y[3000:], lo, hi) <= 0.9
