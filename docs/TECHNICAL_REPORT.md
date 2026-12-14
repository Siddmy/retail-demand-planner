# Technical report

All numbers below are copied from `docs/RESULTS.md`, which is generated from
`artifacts/<dataset>/metrics.json` by `scripts/make_report.py`. If the
pipeline is re-run, RESULTS.md is the source of truth.

## 1. Question

Given sales history up to today, what stock level should each product have
at each location tomorrow? The answer needs a demand distribution, not only a
point forecast, because the best stock level is the demand quantile
`Cu / (Cu + Co)` (newsvendor rule; `Cu` = cost per unit short, `Co` = cost
per unit left over).

## 2. Data

| | Synthetic stores | Real benchmark |
| --- | --- | --- |
| Source | Seeded simulator (`src/demand_planner/synth.py`, seed 42) | UCI Online Retail II, CC BY 4.0 |
| Series | 24 (4 stores x 6 items) | 84 (50 stock codes; UK 50, rest of world 34) |
| Period | 2024-01-01 to 2025-12-31 | 2009-12-01 to 2011-12-08 |
| Target | Demand (sales equal demand, no stockouts) | Recorded sales (gross units invoiced) |
| Known in advance | Calendar, promotion plan | Calendar, closure days |

The real data is cleaned by a streaming, audited script (row counts before
and after every step are in `data/processed/real_cleaning_audit.json` and
docs/EDA.md): exact duplicates, cancellation invoices, non-positive
quantities, non-product codes (postage, fees, manual lines) and non-positive
prices are removed; rows without a customer ID are kept because the units
still left the warehouse. Days with no transaction at all (almost every
Saturday and holiday shutdowns) are flagged as closed, kept as explicit zeros
and excluded from training and scoring. Items were chosen using only data
before the test period.

The EDA shows why the real benchmark is hard: sales are dominated by
occasional bulk orders, the median variance-to-mean ratio is 98, and
yesterday's sales say almost nothing about today's.

## 3. Method

**Features.** All inputs are available the evening before: lags of 1, 2, 3,
7, 14, 21 and 28 days; rolling mean, standard deviation, maximum and non-zero
share (all shifted by one day); 14-day EWMA; expanding mean; mean of the same
weekday over the last four weeks; calendar; the planned promotion flag with
its history; the closure calendar. A test changes the target on day t and
later and asserts that no feature at day t changes.

**Models.** Three rule baselines (same weekday last week, same-weekday mean
over four weeks, 14-day EWMA) and four learned global models (ridge on
log1p units, Poisson GLM, HistGradientBoostingRegressor with Poisson loss,
LightGBM with Poisson or Tweedie loss).

**Validation.** The last 84 days are frozen as the test period. Before it,
four expanding 28-day folds are used for a random search (20 configurations
per tree model, 8 per linear model). In the test period the chosen
configuration is refit at three forecast origins (every 28 days) with frozen
hyper-parameters.

**Uncertainty.** For every test block, a model trained on data before the 56
days preceding the block predicts those 56 days. The scaled residuals
`(y - f) / s(f)` of that window, with `s(f) = sqrt(f)` or `s(f) = f` (chosen
on validation folds), give a grid of 1% to 99% quantiles. A demand quantile
for a test day is `f + q * s(f)`, floored at zero. Nothing from the test
block enters the calibration; tests assert the date ordering.

**Selection.** Within a model family, hyper-parameters are chosen by mean
validation WAPE. The family is chosen by validation **quantile loss**: the
mean pinball loss at the 10, 50, 75 and 90% quantiles divided by total units.
This was a deliberate change made after seeing the real data. WAPE is
minimised by the conditional median, which on bulk-order data is far below
the mean, so WAPE alone rewards a forecast that is systematically low. The
stock decision uses quantiles, so the quantiles are what model selection
should score.

**Decision.** Stock target = calibrated quantile at `Cu / (Cu + Co)`, rounded
up. The simulation charges `Cu` per unit short and `Co` per unit left over,
each day independently, at 1:1 and 3:1, for every model and for the policy
baseline (same-weekday four-week mean with its own calibrated quantiles).

## 4. Results

### Synthetic stores

- Selected: LightGBM. Test WAPE 23.6% against 28.0% for the baseline and
  27.8% for the best rule baseline (EWMA). The simulator's noise floor (true
  mean as the forecast) is 22.8%, so little improvement is left.
- The four learned models are close together (24.5% to 23.5%).
  HistGradientBoosting is slightly better than LightGBM on the test period
  (quantile loss 0.0817 against 0.0824); LightGBM was selected because it was
  marginally ahead on the validation folds (0.0813 against 0.0815). The
  difference is within noise and the report keeps the validation choice.
- 80% interval coverage: 82.1% overall. By volume tier it is 73.7% (high),
  79.6% (mid) and 93.2% (low): pooled residual scaling under-covers large
  series and over-covers small ones.
- Simulated cost against the baseline policy: -15.0% at 1:1 and -15.2% at 3:1.
- The model does not lose to the baseline on any of the 24 series over the
  whole period, but it has the larger absolute error on 39.5% of individual
  series-days.
- SHAP: the 28-day mean, EWMA and 7-day mean dominate, followed by weekday
  terms and the promotion flag.

### Real benchmark

- Selected: ridge on log units, by validation quantile loss (0.3633; Poisson
  GLM 0.3651, HistGradientBoosting 0.3827, LightGBM 0.3839).
- Test quantile loss 0.3335 against 0.3859 for the policy baseline. **The
  14-day EWMA baseline scores 0.3338**, practically the same as the selected
  model. On this data the learned models add next to nothing over a
  well-chosen simple average; the gain is over the weaker weekday baseline.
- Test WAPE 77.8% against 98.4%, with a point bias of -55.6%. The ridge
  model is fitted on log units, so its point forecast is a typical-day value
  far below the mean. That is why its WAPE looks best while its bias is
  worst. The mean-targeting models (Poisson GLM, tree models) have small bias
  and WAPE near 90%. The point forecast of the selected model must not be
  read as expected demand; the dashboard says so.
- 80% interval coverage: 81.0% overall (77.8% to 86.1% by volume tier).
  Intervals are wide: this is honest uncertainty, not precision.
- Simulated cost against the baseline policy: -10.2% at 1:1 and -12.3% at
  3:1. EWMA reaches -8.2% and -12.0%.
- The model loses to the baseline on 6 of 84 series and on 42.9% of
  series-days. The largest single-day losses are bulk orders of one item
  (stock code 22197) that the four-week weekday mean happened to sit closer to.

## 5. What the results support

1. On data with real structure (the simulator), gradient-boosted trees with
   past-only features beat rule baselines by about 16% in WAPE and 15% in
   simulated cost, and get close to the noise floor.
2. On daily wholesale transactions, forecast accuracy is poor for every
   method and a simple EWMA is as good as the learned models for the stock
   decision. Reporting this is more useful than tuning until something wins.
3. Residual-quantile calibration gives close to nominal coverage overall on
   both data sets without any distributional assumption, but coverage varies
   by segment.
4. The metric must match the decision. WAPE and quantile loss rank models
   differently on heavy-tailed data.

## 6. Reproducibility

- `make train` re-runs both pipelines from the committed daily files with
  fixed seeds; `make eval` regenerates the tables.
- Every tuning and test run is logged to MLflow (local file store) and to
  `experiments/<dataset>_runs.jsonl`.
- `data/PROVENANCE.md` records the download URL, date, size and SHA256 of the
  raw file; `make data-real` rebuilds the daily file from it.
- Results were produced on Linux with Python 3.12 and the pinned versions in
  requirements.txt, single-threaded. Bit-identical results on another
  platform or thread count are untested.

See docs/LIMITATIONS_AND_FUTURE.md for what is missing.
