import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("PLANNER_THREADS", "1")  # small data: one thread is fastest and most stable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def synth_small():
    from demand_planner.synth import generate

    df = generate(seed=1, n_days=200)
    keep = df["location"].isin(["S01_Downtown", "S04_Outlet"]) & df["item"].isin(["milk_1l", "sunscreen", "coffee_250g"])
    return df[keep].drop(columns="mu").reset_index(drop=True)


@pytest.fixture(scope="session")
def feat_small(synth_small):
    from demand_planner.features import build_features

    return build_features(synth_small)


TINY_CFG = {
    "name": "synthetic", "data_path": "data/processed/synthetic_daily.csv", "target_label": "demand (test fixture)",
    "test_days": 28, "block_days": 14, "cv_folds": 2, "cv_fold_days": 14, "calib_days": 28, "n_search": 2, "seed": 3,
    "interval_level": 0.8, "policy_baseline": "weekday_mean_4w", "cost_ratios": [[1, 1], [3, 1]],
}


@pytest.fixture(scope="session")
def tiny_run(tmp_path_factory, synth_small):
    """Run the whole pipeline once on a small synthetic set inside a temp folder."""
    from demand_planner import pipeline

    root = tmp_path_factory.mktemp("tiny")
    (root / "data" / "processed").mkdir(parents=True)
    synth_small.to_csv(root / "data" / "processed" / "synthetic_daily.csv", index=False, date_format="%Y-%m-%d")
    result = pipeline.run(dict(TINY_CFG), root=root, use_mlflow=False, explain=False)
    return root, result


@pytest.fixture()
def client(tiny_run, monkeypatch):
    from fastapi.testclient import TestClient

    from demand_planner import api

    root, _ = tiny_run
    monkeypatch.setenv("PLANNER_ARTIFACTS", str(root / "artifacts"))
    api._load.cache_clear()
    return TestClient(api.app)
