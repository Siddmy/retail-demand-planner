# Retail Demand Planner

[![tests](https://github.com/Siddmy/retail-demand-planner/actions/workflows/tests.yml/badge.svg)](https://github.com/Siddmy/retail-demand-planner/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2C7BB6)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Next-day demand forecasts turned into stock decisions: a point forecast, a calibrated 80% interval and a recommended stock target for every product and location.**

![Planner dashboard: forecast history and stock recommendation](docs/screenshots/1_synthetic_01_overview.png)

| Stock recommendation | Model comparison on real data |
| --- | --- |
| ![Stock recommendation card](docs/screenshots/1_synthetic_03_stock_recommendation.png) | ![Model comparison on the real benchmark](docs/screenshots/2_real_04_model_comparison.png) |

Author: Siddhardha Myneni. This is a portfolio project. It has not been deployed and has not been used by a business. Cost figures are simulations with assumed costs.

## Business problem

Every evening a store planner decides how much of each product should be on the shelf tomorrow. Too little loses sales; too much ties up cash and shelf space. A single forecast number does not answer that question, because the right stock level depends on how uncertain tomorrow is and on how much worse a lost sale is than a leftover unit.

## Solution

The project forecasts demand *quantiles* and applies the newsvendor rule: stock up to the `Cu / (Cu + Co)` quantile, where `Cu` is the cost of one unit short and `Co` the cost of one unit left over.

- **Forecasting.** Three rule baselines and four learned models (ridge, Poisson GLM, HistGradientBoosting, LightGBM), tuned with time-aware cross-validation and scored on a frozen 84-day test period at three forecast origins.
- **Uncertainty.** Split-conformal style intervals calibrated on past data only.
- **Decision.** Stock target and order quantity at a chosen shortage/overstock cost ratio, with a cost simulation against the baseline policy.
- **Planner dashboard and REST API.** Pick a data set, location, item and date; see the forecast history, the interval and the recommendation.
- **Two separate data sets.** A seeded synthetic simulator (4 stores x 6 items, two years, promotions, seasonality) and a real benchmark: daily recorded sales of the 50 most frequently sold stock codes in UCI *Online Retail II* (Dec 2009 to Dec 2011).

## Key results (frozen 84-day test period)

Two data sets are evaluated and reported separately. They are never mixed.

- **Synthetic stores (simulated data, 24 product-location series).** A controlled check that the method works when the true demand is known. Use these numbers to judge the pipeline.
- **Real benchmark (UCI Online Retail II, 84 series).** Real recorded sales of a UK online retailer. Use these numbers to judge how hard the real problem is; the result is weak and is reported as such.

The block below is written by `python scripts/make_report.py` from `artifacts/*/metrics.json`. Baseline = mean of the same weekday over the last 4 weeks. The test period was never used for tuning or model selection.

<!-- RESULTS:START -->
| Data set | Selected model | Test WAPE | Baseline WAPE | Test bias | Quantile loss | Baseline quantile loss | 80% interval coverage | Simulated cost 1:1 vs baseline | Simulated cost 3:1 vs baseline |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic stores (sales equal demand) | lightgbm | 23.6% | 28.0% | -1.0% | 0.0824 | 0.0972 | 82.1% | -15.0% | -15.2% |
| Real benchmark: UCI Online Retail II (recorded sales) | ridge | 77.8% | 98.4% | -55.6% | 0.3335 | 0.3859 | 81.0% | -10.2% | -12.3% |

**Synthetic stores (sales equal demand)**

| Model | Type | CV WAPE | CV quantile loss | Test WAPE | Test MAE | Test bias | Test quantile loss | 80% coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| same_weekday_last_week | baseline | 35.4% | 0.1247 | 35.0% | 8.52 | -0.6% | 0.1220 | 83.3% |
| weekday_mean_4w (policy baseline) | baseline | 27.8% | 0.0974 | 28.0% | 6.83 | +0.4% | 0.0972 | 82.8% |
| ewma_14 | baseline | 27.5% | 0.0965 | 27.8% | 6.76 | +0.8% | 0.0956 | 83.1% |
| ridge | learned | 24.4% | 0.0841 | 24.5% | 5.96 | -8.4% | 0.0834 | 82.3% |
| poisson_glm | learned | 24.3% | 0.0833 | 24.1% | 5.86 | -0.7% | 0.0832 | 82.6% |
| hist_gbm | learned | 23.7% | 0.0815 | 23.5% | 5.72 | -1.0% | 0.0817 | 82.5% |
| **lightgbm** (selected) | learned | 23.7% | 0.0813 | 23.6% | 5.76 | -1.0% | 0.0824 | 82.1% |

**Real benchmark: UCI Online Retail II (recorded sales)**

| Model | Type | CV WAPE | CV quantile loss | Test WAPE | Test MAE | Test bias | Test quantile loss | 80% coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| same_weekday_last_week | baseline | 125.4% | 0.5383 | 112.6% | 34.71 | -0.4% | 0.4805 | 81.6% |
| weekday_mean_4w (policy baseline) | baseline | 110.8% | 0.4336 | 98.4% | 30.34 | -5.2% | 0.3859 | 81.3% |
| ewma_14 | baseline | 95.5% | 0.3741 | 83.9% | 25.88 | -18.8% | 0.3338 | 80.5% |
| **ridge** (selected) | learned | 82.2% | 0.3633 | 77.8% | 24.01 | -55.6% | 0.3335 | 81.0% |
| poisson_glm | learned | 105.4% | 0.3651 | 94.0% | 29.00 | +8.8% | 0.3350 | 79.9% |
| hist_gbm | learned | 102.0% | 0.3827 | 93.2% | 28.75 | -2.1% | 0.3451 | 81.4% |
| lightgbm | learned | 95.2% | 0.3839 | 88.1% | 27.18 | -10.6% | 0.3407 | 81.3% |
<!-- RESULTS:END -->

How to read this:

- **Synthetic data.** The learned models clearly beat the rule baselines and are close to the simulator's noise floor (WAPE 22.8%, see [docs/RESULTS.md](docs/RESULTS.md)).
- **Real data is a weak result, and the project says so.** Daily item-level sales of this wholesaler are dominated by irregular bulk orders, so every method has a large error. Ridge has the lowest WAPE, but with a -55.6% bias, and a simple 14-day EWMA matches it on quantile loss (0.3338 vs 0.3335). WAPE and bias have to be read together.
- **Costs are simulated.** They use assumed unit costs and a single-day model. They compare policies; they are not business savings.

## Technology stack

| Area | Tools |
| --- | --- |
| Language | Python 3.12 |
| Data and modelling | pandas, NumPy, SciPy, scikit-learn, LightGBM |
| Explainability | SHAP (TreeExplainer on LightGBM) |
| Experiment tracking | MLflow (local file store) plus a committed JSONL run log |
| API and dashboard | FastAPI, Pydantic, Uvicorn, single-page HTML dashboard with inline SVG |
| Testing | pytest, httpx, Playwright (UI checks and screenshots) |
| Packaging and CI | Makefile, Dockerfile and docker-compose (untested), GitHub Actions (tests run on every push) |

## Architecture

![Architecture](docs/figures/architecture_local.png)

A proposed (not deployed) production design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Repository structure

```
README.md, LICENSE, Makefile, requirements.txt, requirements-dev.txt
Dockerfile, docker-compose.yml   container setup (untested)
.github/workflows/tests.yml      CI workflow (pytest on every push)
configs/                 one YAML per data set (kept fully separate)
data/PROVENANCE.md       download URL, date, size, SHA256, licence, citation
data/processed/          small derived daily files
artifacts/<dataset>/     metrics, test-period predictions, calibration grids
experiments/             JSONL run logs
scripts/                 download, prepare, EDA, report, screenshots, diagram
src/demand_planner/      synth, real_data, features, baselines, models, backtest,
                         intervals, policy, pipeline, explain, tracking, api
tests/                   pytest suite (no network needed)
docs/                    reports, figures, screenshots
```

## Installation and quickstart (Python 3.12)

Tested on Linux and in GitHub Actions (Ubuntu). The same commands should work on macOS, which has not been tested.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

make test        # run the test suite
make serve       # API and dashboard on http://127.0.0.1:8000
```

LightGBM on macOS needs the OpenMP runtime: `brew install libomp`.

The repository already contains the small derived data files and evaluation artifacts, so the tests and the dashboard work straight after installation. To rebuild everything:

```bash
make data        # regenerate the synthetic data (seeded)
make train       # tune, backtest and evaluate both data sets (several minutes each)
make eval        # rebuild docs/RESULTS.md and the results table in this README
make eda         # rebuild docs/EDA.md and its figures
make data-real   # optional: download UCI Online Retail II (~45 MB) and rebuild the daily aggregate
```

## API

Interactive documentation is served at `/docs`. **The API serves stored forecasts from the held-out backtest period; it does not score new data.**

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness and available data sets |
| GET | `/datasets` | Selected model, test period and models per data set |
| GET | `/stores-items?dataset=` | Locations, items and the valid date range |
| GET, POST | `/forecast` | Point forecast, interval, stock target and order quantity |
| GET | `/history` | Actuals and forecasts for one series |
| GET | `/metrics?dataset=` | Full evaluation results |
| GET | `/` | Dashboard |

Examples (responses are real output from the running service):

<!-- API:START -->
```bash
curl -s http://127.0.0.1:8000/health
```
```json
{"status": "ok", "version": "0.1.0", "datasets": ["synthetic", "real"]}
```
```bash
curl -s "http://127.0.0.1:8000/forecast?dataset=synthetic&location=S01_Downtown&item=batteries_aa&date=2025-11-20&on_hand=5&shortage_cost=3&overstock_cost=1"
```
```json
{
  "dataset": "synthetic",
  "location": "S01_Downtown",
  "item": "batteries_aa",
  "item_name": null,
  "date": "2025-11-20",
  "model": "lightgbm",
  "closed_day": false,
  "point_forecast": 3.37,
  "interval_level": 0.8,
  "interval_low": 0.0,
  "interval_high": 8.08,
  "target_quantile": 0.75,
  "stock_target": 6,
  "on_hand": 5.0,
  "order_quantity": 1,
  "baseline_model": "weekday_mean_4w",
  "baseline_forecast": 3.25,
  "baseline_stock_target": 6,
  "recorded_units": 3,
  "test_block": "test_2",
  "note": "Replay of the held-out backtest: the forecast used only data before this day. Costs are assumptions."
}
```
```bash
curl -s -X POST http://127.0.0.1:8000/forecast -H 'Content-Type: application/json' \
  -d '{"dataset": "synthetic", "location": "S01_Downtown", "item": "batteries_aa", "date": "2025-11-20", "on_hand": 5, "shortage_cost": 3, "overstock_cost": 1}'
```
returns the same body. Invalid input gives a clear 4xx error, for example `on_hand=-1`:
```json
{"detail": [{"type": "greater_than_equal", "loc": ["query", "on_hand"], "msg": "Input should be greater than or equal to 0", "input": "-1", "ctx": {"ge": 0.0}}]}
```
(HTTP 422). Unknown data sets, locations and items return 404; a date outside the held-out period or an unknown model returns 422.
<!-- API:END -->

## Testing and CI

- `make test` runs the pytest suite: 98 tests, including leakage tests on the features and the backtest.
- `make check-api` calls every endpoint of a running server.
- `.github/workflows/tests.yml` runs the test suite on GitHub Actions for every push and pull request; the badge at the top shows the latest run.
- `Dockerfile` and `docker-compose.yml` are included but **untested**; they have never been built or run.

What was verified by execution and what was not: [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Limitations and future improvements

- The real target is recorded sales. Demand lost during stockouts is not visible in transaction data.
- The replenishment simulation is a single-day newsvendor with assumed costs: no carry-over stock, lead time, pack size or shelf life.
- The API replays stored test-period forecasts; live scoring of new data is the natural next step.
- Bulk-order-dominated real data needs intermittent-demand methods or order-level modelling.

Full list: [docs/LIMITATIONS_AND_FUTURE.md](docs/LIMITATIONS_AND_FUTURE.md).

## Documentation

- [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md): method, results, discussion
- [docs/RESULTS.md](docs/RESULTS.md): all result tables (generated)
- [docs/EDA.md](docs/EDA.md): exploratory analysis and the cleaning audit
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): current and proposed architecture
- [docs/WORKFLOW_SIMPLE_ENGLISH.md](docs/WORKFLOW_SIMPLE_ENGLISH.md): the workflow in plain English
- [docs/INTERVIEW.md](docs/INTERVIEW.md): 60-second explanation and 20 questions with answers
- [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md): design issues and how each was resolved
- [docs/VERIFICATION.md](docs/VERIFICATION.md): what was verified

## Licence and data attribution

Code: MIT (see [LICENSE](LICENSE)).

Real benchmark data: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The derived files in this repository (daily aggregate, cleaning audit, evaluation artifacts) are shared under the same terms. Raw data is not included; `data/PROVENANCE.md` records where it came from.
