# Retail Demand Planner - common tasks. Use an activated Python 3.12 virtualenv.
PY ?= python
export PYTHONPATH := src
# One thread reproduces the committed results; raise to 2 for speed.
export PLANNER_THREADS ?= 1

.PHONY: install data data-real train train-synthetic train-real eval eda test serve check-api screenshots clean

install:
	$(PY) -m pip install -r requirements.txt -r requirements-dev.txt

data:            ## synthetic data (seeded); the real daily aggregate is already committed
	$(PY) -m demand_planner.synth

data-real:       ## optional: re-download UCI Online Retail II and rebuild the daily aggregate
	$(PY) scripts/download_data.py
	$(PY) scripts/prepare_real_data.py

train: train-synthetic train-real

train-synthetic:
	$(PY) -W ignore -m demand_planner.pipeline --config configs/synthetic.yaml

train-real:
	$(PY) -W ignore -m demand_planner.pipeline --config configs/real.yaml

eval:            ## rebuild result tables in docs/ and README from the metrics JSON files
	$(PY) scripts/make_report.py

eda:
	$(PY) -W ignore scripts/eda.py

test:
	$(PY) -m pytest -q

serve:
	$(PY) -m uvicorn demand_planner.api:app --app-dir src --host 127.0.0.1 --port 8000

check-api:       ## needs a running server (make serve); calls every endpoint
	$(PY) scripts/check_api.py --base http://127.0.0.1:8000

screenshots:     ## needs a running server (make serve) and `python -m playwright install chromium`
	$(PY) scripts/take_screenshots.py

clean:
	rm -rf .pytest_cache mlruns models data/interim
