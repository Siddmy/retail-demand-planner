"""Experiment tracking: MLflow local file store when available, plus a JSONL run log."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


class Tracker:
    """Logs every run to ``experiments/<name>_runs.jsonl`` and, if possible, to ./mlruns."""

    def __init__(self, experiment: str, root: Path, use_mlflow: bool = True):
        self.experiment = experiment
        self.path = root / "experiments" / f"{experiment}_runs.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("")
        self.mlflow = None
        self.backend = "jsonl"
        if use_mlflow:
            try:
                # MLflow 3 keeps the local file store behind an explicit opt-in
                os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
                import mlflow

                mlflow.set_tracking_uri((root / "mlruns").resolve().as_uri())
                mlflow.set_experiment(experiment)
                self.mlflow = mlflow
                self.backend = "mlflow-file-store+jsonl"
            except Exception as exc:  # fall back to the JSONL log only
                self.backend = f"jsonl (mlflow unavailable: {type(exc).__name__})"

    def log(self, run_name: str, params: dict, metrics: dict, tags: dict | None = None) -> None:
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "run": run_name, "params": params, "metrics": metrics, "tags": tags or {}}
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        if self.mlflow is not None:
            try:
                with self.mlflow.start_run(run_name=run_name):
                    self.mlflow.log_params({k: v for k, v in params.items()})
                    self.mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v == v})
                    if tags:
                        self.mlflow.set_tags(tags)
            except Exception as exc:
                self.mlflow = None
                self.backend = f"jsonl (mlflow failed during logging: {type(exc).__name__})"
