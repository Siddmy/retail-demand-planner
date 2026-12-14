"""End-to-end checks on a small run (fast) and on the committed artifacts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demand_planner import baselines, intervals, metrics, policy
from demand_planner.models import LEARNED, make_model, sample_params

ROOT = Path(__file__).resolve().parents[1]


def test_run_writes_all_artifacts(tiny_run):
    root, _ = tiny_run
    out = root / "artifacts" / "synthetic"
    for name in ["metrics.json", "test_predictions.csv", "history.csv", "calibration.json", "cv_results.csv"]:
        assert (out / name).stat().st_size > 0
    assert (root / "experiments" / "synthetic_runs.jsonl").read_text().count("\n") > 10


def test_all_models_are_compared(tiny_run):
    _, result = tiny_run
    names = [r["model"] for r in result["model_table"]]
    assert names == baselines.BASELINES + LEARNED
    assert result["selected_model"] in LEARNED
    for r in result["model_table"]:
        assert np.isfinite(r["test_wape"]) and r["test_wape"] > 0
        assert 0 <= r["test_coverage"] <= 1


def test_selected_model_has_lowest_cv_quantile_loss(tiny_run):
    _, result = tiny_run
    learned = {r["model"]: r["cv_qloss"] for r in result["model_table"] if r["kind"] == "learned"}
    assert result["selected_model"] == min(learned, key=learned.get)


def test_test_period_is_after_all_tuning_data(tiny_run):
    root, result = tiny_run
    pred = pd.read_csv(root / "artifacts" / "synthetic" / "test_predictions.csv", parse_dates=["date"])
    last_cv_end = max(pd.Timestamp(f["end"]) for f in result["splits"]["cv"])
    assert pred["date"].min() > last_cv_end
    assert pred["date"].min() == pd.Timestamp(result["splits"]["test"][0]["start"])
    for f in result["splits"]["test"]:
        assert pd.Timestamp(f["calib_start"]) < pd.Timestamp(f["start"])


def test_reported_metrics_match_prediction_file(tiny_run):
    root, result = tiny_run
    pred = pd.read_csv(root / "artifacts" / "synthetic" / "test_predictions.csv")
    for r in result["model_table"]:
        assert metrics.wape(pred["units"], pred[f"pred_{r['model']}"]) == pytest.approx(r["test_wape"], abs=2e-3)


def test_stock_targets_are_whole_and_ordered_by_cost_ratio(tiny_run):
    root, result = tiny_run
    pred = pd.read_csv(root / "artifacts" / "synthetic" / "test_predictions.csv")
    m = result["selected_model"]
    assert (pred[f"target_3:1_{m}"] >= pred[f"target_1:1_{m}"]).all()
    assert (pred[f"target_1:1_{m}"] % 1 == 0).all() and (pred[f"lo_{m}"] <= pred[f"hi_{m}"]).all()


def test_cost_simulation_matches_recomputation(tiny_run):
    root, result = tiny_run
    pred = pd.read_csv(root / "artifacts" / "synthetic" / "test_predictions.csv")
    row = next(c for c in result["cost_simulation"] if c["model"] == result["selected_model"] and c["ratio"] == "3:1")
    sim = policy.simulate_cost(pred["units"], pred[f"target_3:1_{result['selected_model']}"], 3, 1)
    assert sim["total_cost"] == pytest.approx(row["total_cost"])
    base = next(c for c in result["cost_simulation"] if c["model"] == result["policy_baseline"] and c["ratio"] == "3:1")
    assert base["cost_vs_policy_baseline_pct"] == pytest.approx(0)


def test_failure_cases_are_real_rows(tiny_run):
    root, result = tiny_run
    pred = pd.read_csv(root / "artifacts" / "synthetic" / "test_predictions.csv")
    f = result["failure_cases"]
    assert f["n_series"] == pred.groupby(["location", "item"]).ngroups
    assert all(s["gap"] > 0 for s in f["series"])
    top = f["days"][0]
    hit = pred[(pred["date"] == top["date"]) & (pred["location"] == top["location"]) & (pred["item"] == top["item"])]
    assert len(hit) == 1 and int(hit["units"].iloc[0]) == top["units"]


def test_pipeline_is_deterministic(tiny_run, tmp_path, synth_small):
    from demand_planner import pipeline
    from tests.conftest import TINY_CFG

    (tmp_path / "data" / "processed").mkdir(parents=True)
    synth_small.to_csv(tmp_path / "data" / "processed" / "synthetic_daily.csv", index=False, date_format="%Y-%m-%d")
    again = pipeline.run(dict(TINY_CFG), root=tmp_path, use_mlflow=False, explain=False)
    first = {r["model"]: r["test_wape"] for r in tiny_run[1]["model_table"]}
    second = {r["model"]: r["test_wape"] for r in again["model_table"]}
    assert first == pytest.approx(second)


@pytest.mark.parametrize("name", LEARNED)
def test_every_model_fits_and_predicts_non_negative(name, feat_small):
    from demand_planner.features import model_rows
    from demand_planner.models import fit_predict

    rows = model_rows(feat_small)
    cut = rows["date"].max() - pd.Timedelta(days=20)
    params = sample_params(name, np.random.default_rng(0))
    if "n_estimators" in params:
        params["n_estimators"] = 30
    if "max_iter" in params:
        params["max_iter"] = 30
    pred, model = fit_predict(name, params, rows[rows["date"] <= cut], rows[rows["date"] > cut])
    assert len(pred) == (rows["date"] > cut).sum() and (pred >= 0).all() and np.isfinite(pred).all()
    assert model is not None


def test_unknown_model_name_raises():
    with pytest.raises(KeyError):
        make_model("prophet", {})


def test_pinball_and_quantile_loss():
    assert intervals.pinball([10, 10], [8, 13], 0.75) == pytest.approx(0.75 * 2 + 0.25 * 3)
    y = np.arange(1, 201, dtype=float)
    perfect = intervals.quantile_loss(y, y, y, y, "sqrt")
    assert perfect == pytest.approx(0, abs=1e-9)
    assert intervals.quantile_loss(y, y * 0.5, y, y * 0.5, "linear") > 0
    with pytest.raises(KeyError):
        intervals.scale([1.0], "cubic")


@pytest.mark.parametrize("dataset", ["synthetic", "real"])
def test_committed_metrics_match_committed_predictions(dataset):
    """The numbers quoted in the docs must be reproducible from the committed prediction file."""
    folder = ROOT / "artifacts" / dataset
    if not (folder / "metrics.json").exists():
        pytest.skip("artifacts not built")
    m = json.loads((folder / "metrics.json").read_text())
    pred = pd.read_csv(folder / "test_predictions.csv")
    for r in m["model_table"]:
        assert metrics.wape(pred["units"], pred[f"pred_{r['model']}"]) == pytest.approx(r["test_wape"], abs=2e-3)
        assert metrics.coverage(pred["units"], pred[f"lo_{r['model']}"], pred[f"hi_{r['model']}"]) == pytest.approx(r["test_coverage"], abs=5e-3)
    assert pd.Timestamp(pred["date"].min()) > max(pd.Timestamp(f["end"]) for f in m["splits"]["cv"])
