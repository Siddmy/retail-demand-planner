"""Model factory and random-search spaces for the learned forecasters."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import CATEGORICAL, FEATURES

LEARNED = ["ridge", "poisson_glm", "hist_gbm", "lightgbm"]
ONE_HOT = ["item_code", "location_code", "dow", "month"]
N_JOBS = max(1, min(2, int(os.environ.get("PLANNER_THREADS", "2"))))  # never more than 2 threads


def _linear_preprocessor() -> ColumnTransformer:
    numeric = [c for c in FEATURES if c not in ONE_HOT]
    log_cols = [c for c in numeric if c.startswith(("lag_", "roll_", "ewm_", "expanding_", "wd_mean"))]
    plain = [c for c in numeric if c not in log_cols]
    return ColumnTransformer(
        [
            ("log", Pipeline([("log1p", FunctionTransformer(np.log1p)), ("sc", StandardScaler())]), log_cols),
            ("num", StandardScaler(), plain),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ONE_HOT),
        ]
    )


class _ClippedLogRidge:
    """Ridge on log1p(units); predictions are mapped back and floored at zero."""

    def __init__(self, alpha: float):
        self.pipe = Pipeline([("prep", _linear_preprocessor()), ("model", Ridge(alpha=alpha))])

    def fit(self, X, y):
        self.pipe.fit(X, np.log1p(y))
        return self

    def predict(self, X):
        return np.clip(np.expm1(self.pipe.predict(X)), 0, None)


def make_model(name: str, params: dict, seed: int = 0):
    """Build an unfitted model. All preprocessing lives inside the model, so it is fit on training rows only."""
    if name == "ridge":
        return _ClippedLogRidge(alpha=params.get("alpha", 1.0))
    if name == "poisson_glm":
        return Pipeline([("prep", _linear_preprocessor()), ("model", PoissonRegressor(alpha=params.get("alpha", 1e-3), max_iter=300))])
    if name == "hist_gbm":
        cat_idx = [FEATURES.index(c) for c in CATEGORICAL]
        return HistGradientBoostingRegressor(loss="poisson", categorical_features=cat_idx, random_state=seed, early_stopping=False, **params)
    if name == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(random_state=seed, n_jobs=N_JOBS, verbose=-1, subsample_freq=1, **params)
    raise KeyError(name)


def fit_predict(name: str, params: dict, train: pd.DataFrame, test: pd.DataFrame, seed: int = 0):
    """Fit on ``train`` and predict ``test``; returns (predictions, fitted model)."""
    model = make_model(name, params, seed)
    X, y = train[FEATURES], train["units"].to_numpy(float)
    with threadpool_limits(limits=N_JOBS):  # caps OpenMP and BLAS pools used by scikit-learn
        if name == "lightgbm":
            model.fit(X, y, categorical_feature=CATEGORICAL)
        else:
            model.fit(X, y)
        pred = model.predict(test[FEATURES])
    return np.clip(pred, 0, None), model


def sample_params(name: str, rng: np.random.Generator) -> dict:
    """One random draw from the search space of ``name``."""
    if name in ("ridge", "poisson_glm"):
        lo, hi = (-2, 3) if name == "ridge" else (-5, 0)
        return {"alpha": float(10 ** rng.uniform(lo, hi))}
    if name == "hist_gbm":
        return {
            "learning_rate": float(10 ** rng.uniform(-1.7, -0.7)),
            "max_iter": int(rng.integers(100, 501)),
            "max_leaf_nodes": int(rng.integers(7, 64)),
            "min_samples_leaf": int(rng.integers(10, 101)),
            "l2_regularization": float(10 ** rng.uniform(-2, 1)),
        }
    if name == "lightgbm":
        objective = str(rng.choice(["poisson", "tweedie"]))
        p = {
            "objective": objective,
            "learning_rate": float(10 ** rng.uniform(-1.7, -0.7)),
            "n_estimators": int(rng.integers(100, 601)),
            "num_leaves": int(rng.integers(7, 64)),
            "min_child_samples": int(rng.integers(10, 101)),
            "subsample": float(rng.uniform(0.6, 1.0)),
            "colsample_bytree": float(rng.uniform(0.6, 1.0)),
            "reg_lambda": float(10 ** rng.uniform(-2, 1)),
        }
        if objective == "tweedie":
            p["tweedie_variance_power"] = float(rng.uniform(1.1, 1.6))
        return p
    raise KeyError(name)
