# Limitations and future work

## What this project is not

- It is not deployed and has never been used to place real orders.
- Cost comparisons are simulations with assumed unit costs. They compare two
  policies under the same assumptions; they are not business savings.
- The Dockerfile and docker-compose.yml are **untested**: the image has not
  been built or run yet. The GitHub Actions workflow has **not yet been run
  on GitHub**.
- The quickstart is written for macOS, but all results were produced on
  Linux with Python 3.12. It has not been run on macOS.

## Data

1. **Recorded sales are not demand.** The real data set contains transactions
   only. When an item was out of stock the unmet demand left no trace, so the
   target understates demand on those days and every model trained on it
   inherits that bias. There is no inventory or availability field to correct
   it. Zero-sales days are a mix of "no demand" and "nothing to sell".
2. **The real benchmark is a wholesaler, not a shop shelf.** Many customers
   buy in bulk, so one order can be tens of times a normal day. At daily
   item level most of the variance is not forecastable from history, and the
   mean and median of a day's sales are far apart. The real benchmark is
   useful for showing honest behaviour on hard data, less so as a picture of
   a typical grocery store.
3. **Locations are country groups.** `UK` and `REST` are customer locations,
   not warehouses or stores. `REST` series are sparse (most open days are zero).
4. **Item selection.** Only the 50 stock codes with the most selling days
   before the test period are used, and only those already on sale at the
   start. Results say nothing about new or slow items (no cold start).
5. **Returns are dropped, not netted.** Cancellation invoices are removed, so
   the target is gross sales. Units later returned are still counted as sold.
6. **Duplicate removal is exact-row based.** It removes the overlap between
   the two workbook sheets, but would also remove two genuinely identical
   lines in one invoice.
7. **Closure calendar comes from the data.** A day is "closed" when the
   business recorded no transaction at all. In the test period this is treated
   as a calendar known in advance. Saturdays and public holidays are knowable;
   an unplanned closure would not be.
8. **No price, weather, stock or marketing inputs** on the real data; the
   only known-in-advance inputs are the calendar and the closure flag.
9. **The synthetic data is easy by construction.** Its patterns are exactly
   the kind the features describe, there are no stockouts, no new products,
   no data errors and promotions always follow the plan.

## Modelling and evaluation

1. **One test period per data set** (84 days, three origins). Results depend
   on that window; for the real data it is the pre-Christmas peak.
2. **Selection by two criteria.** Hyper-parameters are chosen by validation
   WAPE and the model family by validation quantile loss. On heavy-tailed
   data these criteria can disagree (WAPE prefers a median-like forecast).
3. **Small random search** (20 configurations per tree model). Better
   settings probably exist.
4. **Global models only.** One model per data set across all series; no
   per-series models, no hierarchy or reconciliation, no intermittent-demand
   methods (Croston, TSB), no classical ETS/ARIMA comparison.
5. **Intervals are marginal, not conditional.** The residual quantiles are
   pooled over all series in the calibration window with one scaling rule.
   Coverage is close to nominal overall but differs by segment; the segment
   tables in docs/RESULTS.md show where. Coverage is also not guaranteed when
   the error distribution shifts between the calibration window and the test
   block (for example at a seasonal peak).
6. **Quantiles are read from a 1% grid** and stock targets are rounded up to
   whole units, which makes very small targets slightly conservative.
7. **Next-day horizon only.** No multi-day or lead-time forecasts.
8. **SHAP values are on the model's log scale** and describe the model, not
   causal effects. A high value for the promotion flag does not prove a lift.

## Replenishment simulation

- Single period per day: every morning the shelf is set to the target and
  leftovers are simply charged the overstock cost.
- Absent: stock carried over to the next day, lead time, order cycles, minimum
  order and pack sizes, shelf life and waste, supplier limits, substitution
  between products, lost-sale versus back-order behaviour.
- The same cost ratio is applied to every item. Real ratios differ by item.
- On the real data, "demand" in the simulation is recorded sales, so the
  shortage counts are themselves affected by the stockout bias above.

## Service

- The API replays stored forecasts for the held-out period. It cannot score a
  new date, a new item or new sales data.
- No authentication, rate limiting, request logging or persistence.
- Only checked with Chromium (through Playwright); other browsers untested.

## Future work, in order of value

1. Add availability data and treat stockout days as censored demand.
2. Multi-period inventory simulation with lead time, carry-over and shelf life.
3. Segment-wise (per volume tier or per series) interval calibration, with
   rolling recalibration and coverage monitoring.
4. Direct quantile models (LightGBM quantile objective) compared with the
   residual-quantile approach on pinball loss.
5. Intermittent-demand baselines for the sparse series.
6. A true scoring path: load the registered model and features for tomorrow.
7. Price and promotion features for real data where they exist.
8. Run the Docker image and the CI workflow, and add a scheduled retraining job.
