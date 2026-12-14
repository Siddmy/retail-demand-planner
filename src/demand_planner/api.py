"""FastAPI service that replays the held-out backtest period.

Run: uvicorn demand_planner.api:app --app-dir src --port 8000

The service does not train anything. It reads the artifacts written by
``demand_planner.pipeline`` (test-period forecasts made with past-only data,
plus the calibration score grids) and turns a forecast into a stock target for
the cost ratio supplied by the caller.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__, intervals, policy

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
DATASETS = ("synthetic", "real")


def artifacts_dir() -> Path:
    return Path(os.environ.get("PLANNER_ARTIFACTS", ROOT / "artifacts"))


class Store:
    """Artifacts of one data set, loaded once."""

    def __init__(self, name: str, folder: Path):
        self.name = name
        self.metrics = json.loads((folder / "metrics.json").read_text())
        self.calibration = json.loads((folder / "calibration.json").read_text())
        self.pred = pd.read_csv(folder / "test_predictions.csv", parse_dates=["date"], dtype={"item": str, "location": str})
        self.history = pd.read_csv(folder / "history.csv", parse_dates=["date"], dtype={"item": str, "location": str})
        names_path = ROOT / "data" / "processed" / f"{name}_item_names.json"
        self.item_names = json.loads(names_path.read_text()) if names_path.exists() else {}
        self.selected = self.metrics["selected_model"]
        self.baseline = self.metrics["policy_baseline"]
        self.models = [r["model"] for r in self.metrics["model_table"]]
        self.series = sorted({(a, b) for a, b in zip(self.history["location"], self.history["item"])})
        self.test_start = pd.Timestamp(self.metrics["splits"]["test"][0]["start"])
        self.test_end = pd.Timestamp(self.metrics["splits"]["test"][-1]["end"])
        self._pred_index = self.pred.set_index(["location", "item", "date"]).sort_index()

    def block_for(self, day: pd.Timestamp) -> str:
        for name, info in self.calibration.items():
            if pd.Timestamp(info["start"]) <= day <= pd.Timestamp(info["end"]):
                return name
        raise KeyError(day)

    def row(self, location: str, item: str, day: pd.Timestamp):
        try:
            return self._pred_index.loc[(location, item, day)]
        except KeyError:
            return None


@lru_cache(maxsize=None)
def _load(name: str, folder: str) -> Store:
    return Store(name, Path(folder))


def available() -> list[str]:
    return [d for d in DATASETS if (artifacts_dir() / d / "metrics.json").exists()]


def get_store(dataset: str) -> Store:
    if dataset not in DATASETS:
        raise HTTPException(404, f"unknown dataset '{dataset}'; choose one of {list(DATASETS)}")
    if dataset not in available():
        raise HTTPException(404, f"no artifacts for dataset '{dataset}'; run the pipeline first")
    return _load(dataset, str(artifacts_dir() / dataset))


class ForecastRequest(BaseModel):
    dataset: str = Field("synthetic", description="synthetic or real")
    location: str = Field(..., min_length=1, description="store (synthetic) or country group (real)")
    item: str = Field(..., min_length=1)
    date: dt.date = Field(..., description="a day inside the held-out test period")
    on_hand: float = Field(0, ge=0, le=1e7, description="units already on the shelf")
    shortage_cost: float = Field(1, gt=0, le=1e6, description="assumed cost of one unit short")
    overstock_cost: float = Field(1, gt=0, le=1e6, description="assumed cost of one unit left over")
    model: str | None = Field(None, description="defaults to the model selected on validation folds")


class ForecastResponse(BaseModel):
    dataset: str
    location: str
    item: str
    item_name: str | None
    date: dt.date
    model: str
    closed_day: bool
    point_forecast: float
    interval_level: float
    interval_low: float
    interval_high: float
    target_quantile: float
    stock_target: int
    on_hand: float
    order_quantity: int
    baseline_model: str
    baseline_forecast: float
    baseline_stock_target: int
    recorded_units: int
    test_block: str | None
    note: str


def make_forecast(req: ForecastRequest) -> ForecastResponse:
    store = get_store(req.dataset)
    if (req.location, req.item) not in store.series:
        locations = sorted({s[0] for s in store.series})
        if req.location not in locations:
            raise HTTPException(404, f"unknown location '{req.location}' for dataset '{req.dataset}'; known: {locations}")
        raise HTTPException(404, f"no series for item '{req.item}' at location '{req.location}'; see /stores-items")
    model = req.model or store.selected
    if model not in store.models:
        raise HTTPException(422, f"unknown model '{model}'; choose one of {store.models}")
    day = pd.Timestamp(req.date)
    if not (store.test_start <= day <= store.test_end):
        raise HTTPException(422, f"date must be inside the held-out period {store.test_start.date()} to {store.test_end.date()}")
    tau = policy.critical_ratio(req.shortage_cost, req.overstock_cost)
    common = dict(
        dataset=req.dataset, location=req.location, item=req.item, item_name=store.item_names.get(req.item), date=req.date, model=model,
        interval_level=store.metrics["interval_level"], target_quantile=round(tau, 4), on_hand=req.on_hand, baseline_model=store.baseline,
    )
    row = store.row(req.location, req.item, day)
    if row is None:  # planned closure: nothing is sold, nothing is scored
        return ForecastResponse(
            **common, closed_day=True, point_forecast=0, interval_low=0, interval_high=0, stock_target=0, order_quantity=0,
            baseline_forecast=0, baseline_stock_target=0, recorded_units=0, test_block=None,
            note="Planned closed day: forecast and stock target are zero by rule.",
        )
    block = store.block_for(day)
    grids = store.calibration[block]["models"]
    level = store.metrics["interval_level"]

    def quantile(name: str, t: float) -> float:
        g = grids[name]
        return float(intervals.quantile_forecast([row[f"pred_{name}"]], intervals.grid_lookup(g["grid"], t), g["scale"])[0])

    target = policy.stock_target(quantile(model, tau))
    return ForecastResponse(
        **common,
        closed_day=False,
        point_forecast=round(float(row[f"pred_{model}"]), 2),
        interval_low=round(quantile(model, (1 - level) / 2), 2),
        interval_high=round(quantile(model, 1 - (1 - level) / 2), 2),
        stock_target=target,
        order_quantity=policy.order_quantity(target, req.on_hand),
        baseline_forecast=round(float(row[f"pred_{store.baseline}"]), 2),
        baseline_stock_target=policy.stock_target(quantile(store.baseline, tau)),
        recorded_units=int(row["units"]),
        test_block=block,
        note="Replay of the held-out backtest: the forecast used only data before this day. Costs are assumptions.",
    )


app = FastAPI(
    title="Retail Demand Planner",
    version=__version__,
    description="Next-day demand forecasts, calibrated intervals and newsvendor stock targets, replayed over a held-out backtest period.",
    docs_url=None,
    redoc_url=None,
)
app.openapi_version = "3.0.3"  # the locally bundled Swagger UI (4.x) does not render OpenAPI 3.1 documents

try:  # serve Swagger UI from the installed package so /docs works without internet access
    from swagger_ui_bundle import swagger_ui_path

    app.mount("/swagger-assets", StaticFiles(directory=swagger_ui_path), name="swagger-assets")
    _SWAGGER = {"swagger_js_url": "/swagger-assets/swagger-ui-bundle.js", "swagger_css_url": "/swagger-assets/swagger-ui.css",
                "swagger_favicon_url": "/swagger-assets/favicon-32x32.png"}
except ImportError:  # fall back to FastAPI's default CDN assets
    _SWAGGER = {}


@app.get("/docs", include_in_schema=False)
def docs() -> HTMLResponse:
    return get_swagger_ui_html(openapi_url=app.openapi_url, title=app.title + " - API docs", **_SWAGGER)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "datasets": available()}


@app.get("/datasets")
def datasets() -> list[dict]:
    out = []
    for name in available():
        s = get_store(name)
        out.append(
            {
                "dataset": name, "target_label": s.metrics["target_label"], "selected_model": s.selected, "policy_baseline": s.baseline,
                "test_start": str(s.test_start.date()), "test_end": str(s.test_end.date()), "series": len(s.series), "models": s.models,
            }
        )
    return out


@app.get("/stores-items")
def stores_items(dataset: str = Query("synthetic")) -> dict:
    s = get_store(dataset)
    by_location: dict[str, list[dict]] = {}
    for loc, item in s.series:
        by_location.setdefault(loc, []).append({"item": item, "name": s.item_names.get(item)})
    return {
        "dataset": dataset, "locations": sorted(by_location), "items_by_location": by_location,
        "test_start": str(s.test_start.date()), "test_end": str(s.test_end.date()), "models": s.models, "selected_model": s.selected,
    }


@app.get("/forecast", response_model=ForecastResponse)
def forecast_get(
    location: str,
    item: str,
    date: dt.date,
    dataset: str = "synthetic",
    on_hand: float = Query(0, ge=0, le=1e7),
    shortage_cost: float = Query(1, gt=0, le=1e6),
    overstock_cost: float = Query(1, gt=0, le=1e6),
    model: str | None = None,
) -> ForecastResponse:
    return make_forecast(ForecastRequest(dataset=dataset, location=location, item=item, date=date, on_hand=on_hand,
                                         shortage_cost=shortage_cost, overstock_cost=overstock_cost, model=model))


@app.post("/forecast", response_model=ForecastResponse)
def forecast_post(req: ForecastRequest) -> ForecastResponse:
    return make_forecast(req)


@app.get("/history")
def history(location: str, item: str, dataset: str = "synthetic", model: str | None = None) -> dict:
    """Actuals for the 8 weeks before the test period plus test-period forecasts, for charting."""
    s = get_store(dataset)
    if (location, item) not in s.series:
        raise HTTPException(404, f"no series for item '{item}' at location '{location}' in dataset '{dataset}'")
    model = model or s.selected
    if model not in s.models:
        raise HTTPException(422, f"unknown model '{model}'; choose one of {s.models}")
    h = s.history[(s.history["location"] == location) & (s.history["item"] == item)]
    p = s.pred[(s.pred["location"] == location) & (s.pred["item"] == item)].set_index("date")
    rows = []
    for r in h.itertuples():
        row = {"date": str(r.date.date()), "units": int(r.units), "promo": int(r.promo), "closed": int(r.closed)}
        if r.date in p.index:
            q = p.loc[r.date]
            row.update(forecast=round(float(q[f"pred_{model}"]), 2), low=round(float(q[f"lo_{model}"]), 2), high=round(float(q[f"hi_{model}"]), 2),
                       baseline=round(float(q[f"pred_{s.baseline}"]), 2))
        rows.append(row)
    return {"dataset": dataset, "location": location, "item": item, "item_name": s.item_names.get(item), "model": model,
            "baseline_model": s.baseline, "test_start": str(s.test_start.date()), "rows": rows}


@app.get("/metrics")
def metrics(dataset: str = "synthetic") -> dict:
    return get_store(dataset).metrics


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def dashboard() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")
