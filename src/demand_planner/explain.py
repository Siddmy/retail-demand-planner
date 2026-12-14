"""Explainability for the tree model: SHAP TreeExplainer, permutation importance as fallback."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def explain_tree_model(model, sample: pd.DataFrame, figure_path: Path, table_path: Path) -> dict:
    """Save a SHAP summary figure and a mean-|SHAP| table for ``model`` on ``sample``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import shap

        values = shap.TreeExplainer(model).shap_values(sample)
        importance = np.abs(values).mean(axis=0)
        shap.summary_plot(values, sample, show=False, max_display=15)
        plt.tight_layout()
        plt.savefig(figure_path, dpi=110)
        plt.close("all")
        method = "shap.TreeExplainer (mean |SHAP| on the model's log scale)"
    except Exception as exc:  # documented fallback
        importance = np.asarray(model.feature_importances_, float)
        fig, ax = plt.subplots(figsize=(7, 5))
        order = np.argsort(importance)[-15:]
        ax.barh(np.array(sample.columns)[order], importance[order])
        fig.tight_layout()
        fig.savefig(figure_path, dpi=110)
        plt.close("all")
        method = f"split-gain importance (SHAP failed: {type(exc).__name__})"
    table = pd.DataFrame({"feature": sample.columns, "importance": importance}).sort_values("importance", ascending=False)
    table.to_csv(table_path, index=False)
    return {"method": method, "n_rows": int(len(sample)), "top_features": table.head(10).round(4).to_dict("records")}
