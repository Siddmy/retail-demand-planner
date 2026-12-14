# Interview notes

Numbers are from docs/RESULTS.md (generated from the metrics files of the
committed runs). This is a personal portfolio project: it was not built for
an employer and has not been deployed.

## 60-second explanation

"I built a small system that helps a store planner decide tomorrow's stock
level for each product. It forecasts next-day demand, puts a calibrated 80%
interval around it, and turns that into a stock target with the newsvendor
rule, so the target depends on how costly a lost sale is compared with a
leftover unit. I ran it on two data sets that I kept completely separate: a
seeded simulator where I know the truth, and the public UCI Online Retail II
transactions. Everything is evaluated on a frozen 84-day test period that was
never used for tuning. On the simulated stores LightGBM cut WAPE from 28.0%
to 23.6% against a same-weekday baseline, close to the 22.8% noise floor, and
cut simulated stocking cost by about 15%. On the real data the honest result
is that daily item sales are dominated by bulk orders, every model is
inaccurate, and a 14-day moving average is as good as the learned models for
the stocking decision. The project also has leakage tests, a FastAPI service
and a dashboard that replays the held-out period."

## 20 technical questions

**1. Why forecast quantiles instead of just the mean?**
The stock decision is asymmetric. With shortage cost Cu and overstock cost
Co, expected cost is minimised by the Cu/(Cu+Co) quantile of demand. At 3:1
that is the 75% quantile, which a mean forecast does not give you.

**2. How do you guarantee there is no leakage in the features?**
Every feature is built from values shifted by at least one day within each
series (lags 1 to 28, rolling statistics on the shifted series). A pytest
changes the target on day t and all later days and asserts the features at
day t are identical. Other tests assert that each fold's last training date
is before its first test date and that the calibration window ends before
the test block starts.

**3. Describe the validation scheme.**
The last 84 days are frozen. Before them, four expanding folds of 28 days are
used for random search and model selection. In the test period the frozen
configuration is refit at three origins, 28 days apart, so there are seven
forecast origins overall and the test period plays no part in any choice.

**4. Which models did you compare and what won?**
Three baselines (same weekday last week, four-week same-weekday mean, 14-day
EWMA) and four learned models (ridge on log units, Poisson GLM,
HistGradientBoosting with Poisson loss, LightGBM with Poisson or Tweedie
loss). LightGBM was selected on the synthetic data (test WAPE 23.6%,
HistGradientBoosting 23.5%, baseline 28.0%). Ridge was selected on the real
data by validation quantile loss.

**5. LightGBM and HistGradientBoosting are almost tied. How did you pick?**
By the rule fixed in advance: lowest validation quantile loss (0.0813 against
0.0815). On the test period HistGradientBoosting was marginally better
(0.0817 against 0.0824). I kept the validation choice and reported both,
because switching after seeing the test result would be selection on the
test set.

**6. Why is model selection based on quantile loss and not WAPE?**
On the real data WAPE was misleading. WAPE is minimised by the median, and
with bulk orders the median is far below the mean. Ridge on log units had the
best WAPE (77.8%) with a bias of -55.6%, while the Poisson models had a small
bias and WAPE near 90%. Pinball loss at the 10/50/75/90% quantiles scores
what the stock decision uses, so I select the model family on that.

**7. How are the prediction intervals built?**
Split-conformal style. For each test block a model trained before the
preceding 56 days predicts those 56 days. I take quantiles of the scaled
residuals (y - f) / s(f), where s is sqrt(f) or f, and a test-day quantile is
f + q * s(f), floored at zero. The scale rule is chosen per model on the
validation folds.

**8. Are the intervals well calibrated?**
Overall yes: 82.1% (synthetic) and 81.0% (real) for a nominal 80%. By
segment, no: on the synthetic data the high-volume tier gets 73.7% and the
low-volume tier 93.2%. Pooled residuals with one scaling rule cannot fit
every series. Segment-wise calibration is the first item of future work.

**9. Why residual quantiles rather than quantile regression?**
One point model plus a calibration step is cheap, works for every model
including the rule baselines (so the policy comparison is fair), and gives
any quantile the cost ratio asks for without retraining. Its weakness is
that the interval shape depends only on the forecast level. A direct
quantile model is listed as future work.

**10. What does the cost simulation do, and what does it leave out?**
For each test day the target is the calibrated quantile, rounded up; cost is
Cu per unit short plus Co per unit left over. It is run at 1:1 and 3:1 for
every model and compared with the same policy driven by the baseline. Days
are independent: no carry-over stock, lead time, pack size or shelf life.
Costs are assumptions, so the output compares policies; it is not savings.

**11. What were the simulated results?**
Synthetic: -15.0% at 1:1 and -15.2% at 3:1 against the baseline policy.
Real: -10.2% and -12.3%, but the EWMA baseline reaches -8.2% and -12.0%, so
most of that gain comes from a better simple average.

**12. Why is the real data so hard?**
It is a wholesaler's transaction log. The EDA shows a median variance-to-mean
ratio of 98, the top 1% of series-days carrying about a fifth of all
units, and near-zero day-to-day autocorrelation. Bulk orders are not
predictable from the item's own history.

**13. How did you clean the real data?**
A streaming script with an audit of row counts at each step: 1,067,371 raw
rows; removed exact duplicates (34,335, mostly the nine days the two workbook
sheets share), cancellation invoices (19,104), non-positive quantities
(3,393), non-product codes such as postage and manual lines (4,759) and
non-positive prices (2,566); 1,003,214 rows kept. Rows without a customer ID
are kept because the goods still shipped.

**14. How do you treat days with no sales?**
Two cases. If the whole business has no transaction that day (104 of 105
Saturdays and holiday shutdowns), the day is flagged closed, kept in the
calendar and excluded from training and scoring. Otherwise a missing
item-day is an explicit zero, which is real information for sparse items.

**15. Why "recorded sales" and not "demand"?**
Transactions cannot show demand that was not served. On stockout days the
recorded value is lower than true demand, and a model trained on it will
under-stock exactly the items that run out. The data has no stock field, so
I state the bias instead of pretending to correct it.

**16. Where does the model lose to the baseline?**
Synthetic: on none of the 24 series over the whole period, but on 39.5% of
single days; the largest misses are at the busiest store: two promotion days
where the model over-predicted the lift and several ordinary high-sales days
it under-predicted. Real: on 6 of 84 series and 42.9% of days; the
largest are bulk orders of one item. The dashboard lists them and opens each
one in the chart.

**17. What did SHAP tell you?**
On the synthetic data the 28-day mean, the EWMA and the 7-day mean dominate,
then weekday features and the promotion flag, which matches how the
simulator works. On the real data the expanding mean and the item identity
dominate: the model has mostly learned each item's level. SHAP is computed
on the LightGBM model, on its log scale, and explains the model only.

**18. How is the experiment tracked?**
Every tuning configuration and test block is logged to MLflow with a local
file store and, in parallel, to a JSONL file that is committed, so the run
history is readable without MLflow.

**19. What does the API do and how is input validated?**
FastAPI with pydantic models. `/forecast` takes location, item, date,
on-hand and the two costs and returns the point forecast, the interval, the
target quantile, the stock target and the order quantity. Unknown series
return 404; dates outside the held-out period, unknown models, negative
on-hand or non-positive costs return 422. It replays stored test-period
forecasts and says so in every response.

**20. What would you do before using this for real orders?**
Get availability data and treat stockouts as censored demand; simulate
inventory over several periods with lead time and shelf life; calibrate
intervals per segment and monitor coverage; add a real scoring path and
retraining schedule; and agree real unit costs with the business, since the
target quantile is driven entirely by them.

## Two portfolio bullets

- Built an end-to-end next-day demand forecasting and replenishment project
  (Python, LightGBM, scikit-learn, FastAPI): past-only features with leakage
  tests, time-aware tuning, calibrated 80% intervals and newsvendor stock
  targets; on a seeded simulation of 24 store-item series, the selected
  model reduced held-out WAPE from 28.0% to 23.6% and simulated stocking cost
  by about 15% against a same-weekday baseline (assumed costs).
- Benchmarked the same pipeline on the public UCI Online Retail II data
  (1.07M transaction rows, audited cleaning, 84 daily series) and reported
  the negative result plainly: with bulk-order-driven sales, a 14-day moving
  average matched the learned models on quantile loss (0.3338 against
  0.3335), and WAPE alone would have selected a forecast biased by -56%.
