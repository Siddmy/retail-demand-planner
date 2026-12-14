"""Render the current local architecture as a PNG (docs/figures/architecture_local.png).

Usage: python scripts/draw_architecture.py
A plain matplotlib drawing, used because mermaid-cli is not part of this project.
The Mermaid source of the same diagram is in docs/ARCHITECTURE.md.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BOXES = {
    # name: (x, y, text, colour)
    "synth": (0.2, 4.6, "synth.py\nseeded simulator", "#e8f1ff"),
    "uci": (0.2, 2.8, "download_data.py\nUCI Online Retail II\n(raw xlsx, not in git)", "#fff3d6"),
    "prep": (3.0, 2.8, "real_data.py\nstream to CSV, clean,\naudit, daily aggregate", "#fff3d6"),
    "daily": (5.8, 3.7, "data/processed/\n*_daily.csv\n(date, location, item, units)", "#eef7ee"),
    "feat": (8.6, 3.7, "features.py\nlags >= 1 day, rolling,\ncalendar, planned promo", "#e8f1ff"),
    "split": (11.4, 4.6, "backtest.py\n4 CV folds +\n3 frozen test blocks", "#e8f1ff"),
    "tune": (11.4, 2.8, "pipeline.py\nrandom search on CV, refit\nper test block, log runs\n(MLflow file store + JSONL)", "#e8f1ff"),
    "cal": (14.2, 4.6, "intervals.py\nscaled residual quantiles\nfrom a past-only window", "#e8f1ff"),
    "pol": (14.2, 2.8, "policy.py\nnewsvendor target,\ncost simulation", "#e8f1ff"),
    "art": (14.2, 0.9, "artifacts/<dataset>/\nmetrics.json, predictions,\ncalibration grids", "#eef7ee"),
    "api": (11.4, 0.9, "api.py (FastAPI)\n/health /stores-items\n/forecast /history /metrics", "#ffe9e6"),
    "ui": (8.6, 0.9, "static/index.html\ndashboard (inline SVG,\nno external assets)", "#ffe9e6"),
    "rep": (14.2, -1.0, "make_report.py, eda.py\ndocs tables and figures", "#f3ecfb"),
}
ARROWS = [
    ("synth", "daily"), ("uci", "prep"), ("prep", "daily"), ("daily", "feat"), ("feat", "split"), ("feat", "tune"),
    ("split", "tune"), ("tune", "cal"), ("cal", "pol"), ("pol", "art"), ("art", "api"), ("api", "ui"), ("art", "rep"),
]
W, H = 2.4, 1.25


def main() -> None:
    fig, ax = plt.subplots(figsize=(15, 7))
    for x, y, text, colour in BOXES.values():
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.03,rounding_size=0.12", fc=colour, ec="#44546a", lw=1.1))
        ax.text(x + W / 2, y + H / 2, text, ha="center", va="center", fontsize=8.3)
    for a, b in ARROWS:
        xa, ya = BOXES[a][0], BOXES[a][1]
        xb, yb = BOXES[b][0], BOXES[b][1]
        if abs(xa - xb) < 0.1:  # vertical
            start = (xa + W / 2, ya if yb < ya else ya + H)
            end = (xb + W / 2, yb + H if yb < ya else yb)
        elif xb > xa:
            start, end = (xa + W, ya + H / 2), (xb, yb + H / 2)
        else:
            start, end = (xa, ya + H / 2), (xb + W, yb + H / 2)
        ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="#44546a", lw=1.1, shrinkA=2, shrinkB=2))
    ax.set_xlim(0, 16.8)
    ax.set_ylim(-1.3, 6.2)
    ax.axis("off")
    ax.set_title("Retail Demand Planner - current local architecture (everything runs on one machine)", fontsize=11)
    out = ROOT / "docs" / "figures" / "architecture_local.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
