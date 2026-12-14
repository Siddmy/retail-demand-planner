import json

import numpy as np
import pandas as pd

from demand_planner.features import FEATURES, model_rows
from demand_planner.tracking import Tracker


def test_tracker_writes_one_json_line_per_run(tmp_path):
    t = Tracker("unit", tmp_path, use_mlflow=False)
    t.log("a", {"model": "x", "alpha": 0.1}, {"cv_wape": 0.5}, {"stage": "cv"})
    t.log("b", {"model": "y"}, {"cv_wape": 0.4})
    lines = [json.loads(line) for line in (tmp_path / "experiments" / "unit_runs.jsonl").read_text().splitlines()]
    assert [r["run"] for r in lines] == ["a", "b"]
    assert lines[0]["params"]["alpha"] == 0.1 and lines[0]["tags"] == {"stage": "cv"}
    assert t.backend == "jsonl"


def test_tracker_starts_a_fresh_log_each_time(tmp_path):
    Tracker("unit", tmp_path, use_mlflow=False).log("old", {}, {"m": 1.0})
    t = Tracker("unit", tmp_path, use_mlflow=False)
    t.log("new", {}, {"m": 2.0})
    assert (tmp_path / "experiments" / "unit_runs.jsonl").read_text().count("\n") == 1


def test_shap_table_covers_every_feature_and_ranks_signal_first(feat_small, tmp_path):
    from demand_planner.explain import explain_tree_model
    from demand_planner.models import fit_predict

    rows = model_rows(feat_small)
    _, model = fit_predict("lightgbm", {"objective": "poisson", "n_estimators": 40, "num_leaves": 7, "learning_rate": 0.1}, rows, rows.head(5))
    info = explain_tree_model(model, rows[FEATURES].head(200), tmp_path / "fig" / "shap.png", tmp_path / "shap.csv")
    table = pd.read_csv(tmp_path / "shap.csv")
    assert set(table["feature"]) == set(FEATURES)
    assert (table["importance"] >= 0).all() and np.isclose(table["importance"].iloc[0], table["importance"].max())
    assert (tmp_path / "fig" / "shap.png").stat().st_size > 5000
    assert info["method"].startswith("shap.TreeExplainer")
    # level features must matter more than the day of the month on this data
    rank = {f: i for i, f in enumerate(table["feature"])}
    assert min(rank["expanding_mean"], rank["roll_mean_28"], rank["ewm_14"]) < rank["day"]
