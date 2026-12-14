# Architecture

Two diagrams: what exists and runs today, and a design for how it could be
operated in production. Only the first one has been built.

## 1. Current local architecture (built and run)

Everything runs on one machine from the command line. There is no database,
no scheduler and no cloud service. The API does not train or score models; it
replays forecasts that the pipeline wrote for the held-out test period.

![current local architecture](figures/architecture_local.png)

(PNG drawn by `python scripts/draw_architecture.py`; the Mermaid source below shows the same flow.)

```mermaid
flowchart LR
    subgraph Data
        S[synth.py<br/>seeded simulator] --> D[(data/processed<br/>*_daily.csv)]
        U[download_data.py<br/>UCI Online Retail II<br/>raw xlsx, git-ignored] --> R[real_data.py<br/>stream, clean, audit,<br/>daily aggregate]
        R --> D
    end
    subgraph "Training and evaluation (pipeline.py, one run per data set)"
        D --> F[features.py<br/>lags >= 1 day, rolling stats,<br/>calendar, planned promo]
        F --> B[backtest.py<br/>4 expanding CV folds<br/>+ 3 frozen test blocks]
        B --> T[random search on CV folds<br/>ridge, Poisson GLM,<br/>HistGBM, LightGBM + 3 baselines]
        T --> C[intervals.py<br/>residual quantiles calibrated<br/>on the 56 days before each block]
        C --> P[policy.py<br/>newsvendor stock target<br/>+ cost simulation]
        T -.-> M[tracking.py<br/>MLflow file store ./mlruns<br/>+ experiments/*.jsonl]
        T --> X[explain.py<br/>SHAP TreeExplainer]
    end
    P --> A[(artifacts/dataset/<br/>metrics.json, test_predictions.csv,<br/>calibration.json, history.csv)]
    X --> A
    subgraph Serving
        A --> API[api.py FastAPI<br/>/health /datasets /stores-items<br/>/forecast /history /metrics /docs]
        API --> UI[static/index.html<br/>dashboard, inline SVG,<br/>no external assets]
    end
    A --> DOC[make_report.py, eda.py<br/>docs tables and figures]
```

### Components

| Part | File | What it does |
| --- | --- | --- |
| Simulator | `src/demand_planner/synth.py` | Seeded daily demand for 4 stores x 6 items with weekday pattern, annual season, trend, planned promotions and negative-binomial noise. Sales equal demand. |
| Real data preparation | `scripts/download_data.py`, `scripts/prepare_real_data.py`, `src/demand_planner/real_data.py` | Download with SHA256, stream the workbook to CSV, apply the cleaning rules with a row-count audit, aggregate to daily units, fill missing days with zeros. |
| Features | `src/demand_planner/features.py` | Lags of 1 to 28 days, rolling statistics on values up to t-1, calendar fields, planned promotion and closure flags. |
| Splits | `src/demand_planner/backtest.py` | Expanding validation folds followed by frozen test blocks; calibration window before every block. |
| Models | `src/demand_planner/baselines.py`, `src/demand_planner/models.py` | Three rule baselines, ridge on log units, Poisson GLM, HistGradientBoosting (Poisson), LightGBM (Poisson or Tweedie). |
| Uncertainty | `src/demand_planner/intervals.py` | Scaled residual quantiles (split-conformal style) on a past-only window; pinball loss. |
| Decision | `src/demand_planner/policy.py` | Target quantile Cu/(Cu+Co), stock target, order quantity, single-period cost simulation. |
| Orchestration | `src/demand_planner/pipeline.py` | Tuning, selection, frozen test, segments, failure cases, artifacts. |
| Tracking | `src/demand_planner/tracking.py` | MLflow local file store plus a JSONL run log that is committed. |
| Service | `src/demand_planner/api.py`, `src/demand_planner/static/index.html` | Read-only replay API with validation and the dashboard. |

### Data contracts

- Daily file: `date, location, item, units, promo, closed` with one row per series per calendar day.
- `artifacts/<dataset>/test_predictions.csv`: one row per scored series-day with `pred_`, `lo_`, `hi_` and `target_` columns for every model.
- `artifacts/<dataset>/calibration.json`: for every test block and model, the error-scale option and the 1% to 99% score-quantile grid. The API turns any cost ratio into a stock target from this grid without loading a model.

## 2. Proposed production architecture (proposed design, not deployed)

**Nothing in this section exists.** It is a design sketch of how the same logic
could be run daily for a real retailer. None of it has been built, deployed or
tested, and the names of services stand for a category of tool.

```mermaid
flowchart TB
    subgraph Sources
        POS[POS / order transactions]
        INV[Inventory and availability<br/>on-hand, stockout flags]
        CAL[Promotion and closure calendar]
    end
    subgraph "Data platform (proposed)"
        POS --> ING[Daily ingestion job<br/>schema and volume checks]
        INV --> ING
        CAL --> ING
        ING --> WH[(Warehouse tables<br/>daily units by store and item)]
        WH --> FS[Feature job<br/>same code as features.py,<br/>point-in-time correct]
    end
    subgraph "Model lifecycle (proposed)"
        FS --> TR[Weekly retraining job<br/>expanding window, frozen params]
        TR --> REG[(Model registry<br/>model + calibration grid + metrics)]
        REG --> GATE{Promotion gate<br/>quantile loss and coverage<br/>vs current model and baseline}
        TUNE[Quarterly re-tuning<br/>time-aware CV] --> TR
    end
    subgraph "Daily scoring (proposed)"
        GATE --> SC[Nightly batch scoring<br/>next-day quantiles per store and item]
        FS --> SC
        SC --> REC[(Recommendations table<br/>stock target, order quantity)]
    end
    subgraph Consumers
        REC --> APIP[Planner API and dashboard]
        REC --> ERP[Replenishment / ordering system]
        PLAN[Store planner] --> APIP
        PLAN -- overrides --> REC
    end
    subgraph "Monitoring (proposed)"
        REC --> MON[Daily monitoring<br/>WAPE, bias, interval coverage,<br/>feature drift, data freshness]
        WH --> MON
        MON -- alert or fall back to baseline --> GATE
    end
```

### What would have to change to get there

| Topic | Today | Needed for production |
| --- | --- | --- |
| Demand vs sales | Target is recorded sales | Availability data to mark stockout days and treat them as censored |
| Serving | Replays stored test-period forecasts | Nightly scoring of tomorrow with the registered model and latest features |
| Inventory logic | Single-day newsvendor, no carry-over | Lead times, order cycles, pack sizes, shelf life, on-order stock |
| Costs | Assumed ratios 1:1 and 3:1 | Item-level margin, holding and waste costs agreed with the business |
| Calibration | Residual window of 56 days per block | Rolling recalibration with coverage alarms by segment |
| Operations | Manual commands | Orchestrated jobs, retries, data quality checks, access control, audit log |
| Fallback | None | Automatic fallback to the weekday baseline when checks fail |
