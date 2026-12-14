"""End-to-end run for one data set: tune on CV folds, evaluate on the frozen test period.

Usage: python -m demand_planner.pipeline --config configs/synthetic.yaml

Stages
1. Build features (past-only) and chronological splits.
2. Random search per learned model on the expanding CV folds (test never touched).
3. Pick the learned model family with the lowest CV quantile (pinball) loss,
   the loss that matches the stock-target decision.
4. Frozen test: for each test block (forecast origin) refit every model with its
   frozen hyper-parameters on all earlier data, and calibrate quantiles on the
   window just before the block using a model trained before that window.
5. Write metrics, predictions, calibration grids, failure cases and the run log.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from . import baselines, intervals, metrics, policy  # noqa: E402
from .backtest import calibration_frames, make_splits, split_frame  # noqa: E402
from .features import FEATURES, KEYS, build_features, model_rows  # noqa: E402
from .models import LEARNED, fit_predict, sample_params  # noqa: E402
from .tracking import Tracker  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TIERS = ["low", "mid", "high"]


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def load_data(cfg: dict, root: Path = ROOT) -> pd.DataFrame:
    df = pd.read_csv(root / cfg["data_path"], parse_dates=["date"], dtype={"item": str, "location": str})
    return df


def volume_tiers(history: pd.DataFrame) -> pd.DataFrame:
    """Low/mid/high tier per series from mean units in ``history`` (pre-test data only)."""
    means = history[history["closed"] == 0].groupby(KEYS)["units"].mean().rename("mean_units").reset_index()
    ranks = means["mean_units"].rank(method="first")
    means["tier"] = pd.cut(ranks, bins=3, labels=TIERS).astype(str)
    return means[KEYS + ["tier"]]


def predict_any(name: str, params: dict, train: pd.DataFrame, test: pd.DataFrame, seed: int):
    if name in baselines.BASELINES:
        return baselines.predict(test, name), None
    return fit_predict(name, params, train, test, seed)


def cross_validate(name: str, params: dict, rows: pd.DataFrame, folds, seed: int) -> dict:
    """Mean and per-fold WAPE/MAE of one configuration over the CV folds."""
    per_fold = []
    for fold in folds:
        train, val = split_frame(rows, fold)
        pred, _ = predict_any(name, params, train, val, seed)
        per_fold.append(metrics.summary(val["units"], pred))
    return {
        "cv_wape": float(np.mean([m["wape"] for m in per_fold])),
        "cv_mae": float(np.mean([m["mae"] for m in per_fold])),
        "cv_bias": float(np.mean([m["bias"] for m in per_fold])),
        "cv_wape_folds": [m["wape"] for m in per_fold],
    }


def decision_loss(name: str, params: dict, rows: pd.DataFrame, folds, seed: int) -> dict:
    """CV quantile loss per error-scale option for one tuned configuration.

    The validation predictions of fold k-1 (out of sample and earlier in time)
    calibrate the quantiles scored on fold k, so no future data is involved and
    no extra model fits are needed. The first fold only supplies calibration.
    """
    preds = []
    for fold in folds:
        train, val = split_frame(rows, fold)
        pred, _ = predict_any(name, params, train, val, seed)
        preds.append((val["units"].to_numpy(float), pred))
    out = {}
    for kind in intervals.SCALES:
        losses = [intervals.quantile_loss(preds[k][0], preds[k][1], preds[k - 1][0], preds[k - 1][1], kind) for k in range(1, len(preds))]
        out[kind] = float(np.mean(losses))
    return out


def tune(rows: pd.DataFrame, folds, cfg: dict, tracker: Tracker) -> tuple[dict, list[dict]]:
    """Random search on CV folds. Returns best params per model and the full result log."""
    rng = np.random.default_rng(cfg["seed"])
    results, best = [], {}
    for name in baselines.BASELINES:
        res = cross_validate(name, {}, rows, folds, cfg["seed"])
        results.append({"model": name, "params": {}, **res})
        tracker.log(f"cv-{name}", {"model": name}, {k: v for k, v in res.items() if k != "cv_wape_folds"}, {"stage": "cv"})
        best[name] = {"params": {}, **res}
    for name in LEARNED:
        n_trials = cfg["n_search"] if name in ("hist_gbm", "lightgbm") else min(8, cfg["n_search"])
        for trial in range(n_trials):
            params = sample_params(name, rng)
            t0 = time.time()
            res = cross_validate(name, params, rows, folds, cfg["seed"])
            res["fit_seconds"] = round(time.time() - t0, 2)
            results.append({"model": name, "params": params, **res})
            tracker.log(
                f"cv-{name}-{trial:02d}",
                {"model": name, **params},
                {k: v for k, v in res.items() if k != "cv_wape_folds"},
                {"stage": "cv"},
            )
            if name not in best or res["cv_wape"] < best[name]["cv_wape"]:
                best[name] = {"params": params, **res}
        print(f"tuned {name}: best cv_wape={best[name]['cv_wape']:.4f}", flush=True)
    for name, info in best.items():
        by_scale = decision_loss(name, info["params"], rows, folds, cfg["seed"])
        info["scale"] = min(by_scale, key=by_scale.get)
        info["cv_qloss"] = by_scale[info["scale"]]
        info["cv_qloss_by_scale"] = by_scale
        tracker.log(f"cv-decision-{name}", {"model": name, "scale": info["scale"]},
                    {"cv_qloss": info["cv_qloss"], **{f"cv_qloss_{k}": v for k, v in by_scale.items()}}, {"stage": "cv_decision"})
    return best, results


def evaluate_test(rows: pd.DataFrame, splits, best: dict, cfg: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Refit per test block with frozen params; add point forecasts and calibrated quantiles."""
    names = baselines.BASELINES + LEARNED
    lo_tau = (1 - cfg["interval_level"]) / 2
    hi_tau = 1 - lo_tau
    taus = {f"{cu}:{co}": policy.critical_ratio(cu, co) for cu, co in cfg["cost_ratios"]}
    parts, grids, last_models = [], {}, {}
    for fold in splits.test:
        train, block = split_frame(rows, fold)
        cal_train, cal = calibration_frames(rows, fold)
        block = block.copy()
        block["block"] = fold.name
        grids[fold.name] = {"start": str(fold.start.date()), "end": str(fold.end.date()), "calib_start": str(fold.calib_start.date()), "n_calibration": int(len(cal)), "models": {}}
        for name in names:
            params, kind = best[name]["params"], best[name]["scale"]
            pred, model = predict_any(name, params, train, block, cfg["seed"])
            cal_pred, _ = predict_any(name, params, cal_train, cal, cfg["seed"])
            grid = intervals.score_grid(intervals.scores(cal["units"], cal_pred, kind))
            grids[fold.name]["models"][name] = {"scale": kind, "grid": grid}
            block[f"cal_qloss_{name}"] = intervals.quantile_loss(block["units"], pred, cal["units"], cal_pred, kind)
            block[f"pred_{name}"] = pred
            block[f"lo_{name}"] = intervals.quantile_forecast(pred, intervals.grid_lookup(grid, lo_tau), kind)
            block[f"hi_{name}"] = intervals.quantile_forecast(pred, intervals.grid_lookup(grid, hi_tau), kind)
            for label, tau in taus.items():
                q = intervals.quantile_forecast(pred, intervals.grid_lookup(grid, tau), kind)
                block[f"target_{label}_{name}"] = np.ceil(q - 1e-9)
            if model is not None:
                last_models[name] = model
        parts.append(block)
        print(f"evaluated {fold.name}", flush=True)
    return pd.concat(parts, ignore_index=True), grids, last_models


def failure_cases(test: pd.DataFrame, model: str, base: str, top: int = 15) -> dict:
    """Series and single days where the selected model is worse than the baseline."""
    series = []
    for key, part in test.groupby(KEYS):
        mw, bw = metrics.wape(part["units"], part[f"pred_{model}"]), metrics.wape(part["units"], part[f"pred_{base}"])
        series.append({"location": key[0], "item": key[1], "model_wape": mw, "baseline_wape": bw, "gap": mw - bw, "mean_units": float(part["units"].mean())})
    losing = sorted([s for s in series if s["gap"] > 0], key=lambda s: -s["gap"])
    d = test.assign(
        model_abs_err=(test["units"] - test[f"pred_{model}"]).abs(),
        base_abs_err=(test["units"] - test[f"pred_{base}"]).abs(),
    )
    d["extra_error"] = d["model_abs_err"] - d["base_abs_err"]
    days = d.sort_values("extra_error", ascending=False).head(top)
    day_rows = [
        {
            "date": str(r.date.date()), "location": r.location, "item": r.item, "units": int(r.units), "promo": int(r.promo),
            "model_forecast": round(float(getattr(r, f"pred_{model}")), 2), "baseline_forecast": round(float(getattr(r, f"pred_{base}")), 2),
            "extra_abs_error": round(float(r.extra_error), 2),
        }
        for r in days.itertuples()
    ]
    return {
        "n_series": len(series),
        "n_series_model_loses": len(losing),
        "share_days_model_loses": float((d["extra_error"] > 0).mean()),
        "series": losing[:top],
        "closest_series": sorted(series, key=lambda s: -s["gap"])[:top],
        "days": day_rows,
    }


def build_metrics(test: pd.DataFrame, best: dict, selected: str, cfg: dict) -> dict:
    names = baselines.BASELINES + LEARNED
    base = cfg["policy_baseline"]
    y = test["units"]
    table = []
    for name in names:
        row = {"model": name, "kind": "baseline" if name in baselines.BASELINES else "learned", "cv_wape": best[name]["cv_wape"], "cv_mae": best[name]["cv_mae"],
               "cv_bias": best[name]["cv_bias"], "cv_qloss": best[name]["cv_qloss"], "error_scale": best[name]["scale"]}
        row.update({f"test_{k}": v for k, v in metrics.summary(y, test[f"pred_{name}"]).items()})
        row["test_coverage"] = metrics.coverage(y, test[f"lo_{name}"], test[f"hi_{name}"])
        blocks = test.groupby("block")
        row["test_qloss"] = float(np.average(blocks[f"cal_qloss_{name}"].first(), weights=blocks["units"].sum()))
        row["test_interval_width"] = float((test[f"hi_{name}"] - test[f"lo_{name}"]).mean())
        table.append(row)
    per_block = [
        {"block": b, "start": str(p["date"].min().date()), "end": str(p["date"].max().date()), **metrics.summary(p["units"], p[f"pred_{selected}"]),
         "baseline_wape": metrics.wape(p["units"], p[f"pred_{base}"]), "coverage": metrics.coverage(p["units"], p[f"lo_{selected}"], p[f"hi_{selected}"])}
        for b, p in test.groupby("block")
    ]
    seg_frame = test.assign(promo_flag=np.where(test["promo"] == 1, "promo", "no promo"), weekday=test["date"].dt.day_name())
    segments = {}
    for seg in ["location", "item", "promo_flag", "weekday", "tier"]:
        segments[seg] = metrics.by_segment(seg_frame, seg, f"pred_{selected}", f"pred_{base}", f"lo_{selected}", f"hi_{selected}")
    costs = []
    for cu, co in cfg["cost_ratios"]:
        label = f"{cu}:{co}"
        base_cost = policy.simulate_cost(y, test[f"target_{label}_{base}"], cu, co)
        for name in names:
            sim = policy.simulate_cost(y, test[f"target_{label}_{name}"], cu, co)
            sim.update({"ratio": label, "target_quantile": policy.critical_ratio(cu, co), "model": name,
                        "cost_vs_policy_baseline_pct": 100 * (sim["total_cost"] / base_cost["total_cost"] - 1)})
            costs.append(sim)
    return {
        "model_table": table,
        "selected_blocks": per_block,
        "segments": segments,
        "cost_simulation": costs,
        "failure_cases": failure_cases(test, selected, base),
    }


def run(cfg: dict, root: Path = ROOT, out_dir: Path | None = None, use_mlflow: bool = True, explain: bool = True) -> dict:
    t_start = time.time()
    out = out_dir or root / "artifacts" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(cfg, root)
    splits = make_splits(df["date"].max(), cfg["test_days"], cfg["block_days"], cfg["cv_folds"], cfg["cv_fold_days"], cfg["calib_days"])
    feat = build_features(df)
    feat = feat.merge(volume_tiers(feat[feat["date"] < splits.test_start]), on=KEYS, how="left")
    rows = model_rows(feat)
    pre_test = rows[rows["date"] < splits.test_start]
    tracker = Tracker(cfg["name"], root, use_mlflow)

    best, cv_results = tune(pre_test, splits.cv, cfg, tracker)
    learned_rank = sorted(LEARNED, key=lambda n: best[n]["cv_qloss"])
    selected = learned_rank[0]
    best_baseline = min(baselines.BASELINES, key=lambda n: best[n]["cv_wape"])

    test, grids, last_models = evaluate_test(rows, splits, best, cfg)
    result = build_metrics(test, best, selected, cfg)
    for row in result["model_table"]:
        tracker.log(f"test-{row['model']}", {"model": row["model"], **best[row["model"]]["params"]},
                    {k: v for k, v in row.items() if k.startswith("test_")}, {"stage": "frozen_test"})
    result.update(
        {
            "dataset": cfg["name"],
            "target_label": cfg["target_label"],
            "selected_model": selected,
            "selection_rule": "hyper-parameters: lowest mean CV WAPE within each model family; model family: lowest CV quantile loss (mean pinball at 10/50/75/90% over total units) among learned models; the test period is not used",
            "cv_ranking": learned_rank,
            "best_baseline_cv": best_baseline,
            "policy_baseline": cfg["policy_baseline"],
            "interval_level": cfg["interval_level"],
            "best_params": {n: best[n]["params"] for n in LEARNED},
            "error_scale": {n: best[n]["scale"] for n in best},
            "splits": {
                "cv": [{"name": f.name, "start": str(f.start.date()), "end": str(f.end.date())} for f in splits.cv],
                "test": [{"name": f.name, "start": str(f.start.date()), "end": str(f.end.date()), "calib_start": str(f.calib_start.date())} for f in splits.test],
            },
            "data": {
                "rows": int(len(df)), "series": int(df.groupby(KEYS).ngroups), "first_date": str(df["date"].min().date()), "last_date": str(df["date"].max().date()),
                "train_rows_before_test": int(len(pre_test)), "test_rows_scored": int(len(test)), "closed_days_excluded_from_scoring": int((feat[feat["date"] >= splits.test_start]["closed"] == 1).sum()),
            },
            "n_search": cfg["n_search"],
            "seed": cfg["seed"],
            "tracking_backend": tracker.backend,
        }
    )
    truth_path = (root / cfg["data_path"]).with_name("synthetic_truth.csv")
    if cfg["name"] == "synthetic" and truth_path.exists():
        truth = pd.read_csv(truth_path, parse_dates=["date"])
        m = test.merge(truth, on=["date"] + KEYS, how="left")
        result["oracle_true_mean"] = metrics.summary(m["units"], m["mu"])

    if explain:
        from .explain import explain_tree_model

        sample = test[FEATURES].sample(min(2000, len(test)), random_state=cfg["seed"])
        result["explainability"] = explain_tree_model(last_models["lightgbm"], sample, root / "docs" / "figures" / f"{cfg['name']}_shap_summary.png", out / "shap_importance.csv")

    keep = ["date", "location", "item", "units", "promo", "closed", "tier", "block"] + [c for c in test.columns if c.startswith(("pred_", "lo_", "hi_", "target_"))]
    test[keep].round(3).to_csv(out / "test_predictions.csv", index=False, date_format="%Y-%m-%d")
    hist = feat[(feat["date"] >= splits.test_start - pd.Timedelta(days=56))][["date", "location", "item", "units", "promo", "closed"]]
    hist.to_csv(out / "history.csv", index=False, date_format="%Y-%m-%d")
    (out / "calibration.json").write_text(json.dumps(grids))
    pd.DataFrame([{**{k: v for k, v in r.items() if k not in ("params", "cv_wape_folds")}, "params": json.dumps(r["params"])} for r in cv_results]).to_csv(out / "cv_results.csv", index=False)
    (root / "models").mkdir(exist_ok=True)
    joblib.dump(last_models[selected], root / "models" / f"{cfg['name']}_{selected}.joblib")
    result["runtime_seconds"] = round(time.time() - t_start, 1)
    (out / "metrics.json").write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Tune, backtest and evaluate one data set")
    ap.add_argument("--config", required=True)
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument("--no-explain", action="store_true")
    args = ap.parse_args()
    result = run(load_config(args.config), use_mlflow=not args.no_mlflow, explain=not args.no_explain)
    print(f"selected={result['selected_model']} tracking={result['tracking_backend']} runtime={result['runtime_seconds']}s")
    for row in result["model_table"]:
        print(f"{row['model']:<24} cv_wape={row['cv_wape']:.4f} cv_qloss={row['cv_qloss']:.4f} scale={row['error_scale']:<6} test_qloss={row['test_qloss']:.4f} test_wape={row['test_wape']:.4f} test_mae={row['test_mae']:.3f} bias={row['test_bias']:+.4f} cov={row['test_coverage']:.3f}")


if __name__ == "__main__":
    main()
