#!/usr/bin/env bash
# Train and evaluate both data sets, one after the other (keeps memory low).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
export PYTHONPATH=src
export PLANNER_THREADS="${PLANNER_THREADS:-1}"
"$PY" -W ignore -m demand_planner.pipeline --config configs/synthetic.yaml
"$PY" -W ignore -m demand_planner.pipeline --config configs/real.yaml
