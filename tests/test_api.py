import pytest


@pytest.fixture()
def meta(client):
    return client.get("/stores-items", params={"dataset": "synthetic"}).json()


def q(meta, **over):
    loc = meta["locations"][0]
    base = {"dataset": "synthetic", "location": loc, "item": meta["items_by_location"][loc][0]["item"], "date": meta["test_start"]}
    base.update(over)
    return base


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and "synthetic" in r.json()["datasets"]


def test_datasets_and_metadata(client, meta):
    d = client.get("/datasets").json()
    assert d[0]["dataset"] == "synthetic" and d[0]["selected_model"] in d[0]["models"]
    assert meta["locations"] == ["S01_Downtown", "S04_Outlet"]
    assert len(meta["items_by_location"]["S01_Downtown"]) == 3
    assert meta["test_start"] < meta["test_end"]


def test_forecast_get_returns_consistent_recommendation(client, meta):
    r = client.get("/forecast", params=q(meta, on_hand=5, shortage_cost=3, overstock_cost=1))
    assert r.status_code == 200
    f = r.json()
    assert f["target_quantile"] == pytest.approx(0.75)
    assert f["interval_low"] <= f["interval_high"]
    assert f["stock_target"] >= 0 and f["order_quantity"] == max(0, f["stock_target"] - 5)
    assert f["model"] == meta["selected_model"] and f["closed_day"] is False


def test_forecast_post_matches_get(client, meta):
    params = q(meta, on_hand=2, shortage_cost=1, overstock_cost=1)
    assert client.post("/forecast", json=params).json() == client.get("/forecast", params=params).json()


def test_higher_shortage_cost_never_lowers_target(client, meta):
    targets = [client.get("/forecast", params=q(meta, shortage_cost=c)).json()["stock_target"] for c in (0.25, 1, 3, 9, 50)]
    assert targets == sorted(targets)


def test_order_quantity_is_zero_when_overstocked(client, meta):
    assert client.get("/forecast", params=q(meta, on_hand=100000)).json()["order_quantity"] == 0


def test_model_override(client, meta):
    r = client.get("/forecast", params=q(meta, model="weekday_mean_4w")).json()
    assert r["model"] == "weekday_mean_4w" and r["point_forecast"] == pytest.approx(r["baseline_forecast"])


@pytest.mark.parametrize(
    "override,status,fragment",
    [
        ({"dataset": "nope"}, 404, "unknown dataset"),
        ({"location": "S99"}, 404, "unknown location"),
        ({"item": "unicorn"}, 404, "no series"),
        ({"date": "1999-01-01"}, 422, "held-out period"),
        ({"model": "magic"}, 422, "unknown model"),
    ],
)
def test_clear_errors_for_bad_lookups(client, meta, override, status, fragment):
    r = client.get("/forecast", params=q(meta, **override))
    assert r.status_code == status and fragment in r.json()["detail"]


@pytest.mark.parametrize("override", [{"on_hand": -1}, {"shortage_cost": 0}, {"overstock_cost": -2}, {"date": "not-a-date"}, {"on_hand": "many"}])
def test_validation_errors_get(client, meta, override):
    assert client.get("/forecast", params=q(meta, **override)).status_code == 422


def test_validation_errors_post(client, meta):
    assert client.post("/forecast", json=q(meta, shortage_cost=0)).status_code == 422
    body = q(meta)
    del body["item"]
    r = client.post("/forecast", json=body)
    assert r.status_code == 422 and r.json()["detail"][0]["loc"][-1] == "item"
    assert client.get("/forecast", params={"dataset": "synthetic"}).status_code == 422


def test_history_has_actuals_then_forecasts(client, meta):
    p = q(meta)
    h = client.get("/history", params={k: p[k] for k in ("dataset", "location", "item")}).json()
    before = [r for r in h["rows"] if r["date"] < meta["test_start"]]
    inside = [r for r in h["rows"] if r["date"] >= meta["test_start"]]
    assert before and all("forecast" not in r for r in before)
    assert inside and all(r["low"] <= r["high"] for r in inside)
    assert client.get("/history", params={"dataset": "synthetic", "location": "x", "item": "y"}).status_code == 404


def test_metrics_endpoint(client):
    m = client.get("/metrics", params={"dataset": "synthetic"}).json()
    assert {"model_table", "segments", "cost_simulation", "failure_cases", "splits"} <= set(m)
    assert set(m["segments"]) == {"location", "item", "promo_flag", "weekday", "tier"}
    assert client.get("/metrics", params={"dataset": "real"}).status_code == 404  # not built in the test fixture


def test_dashboard_and_openapi(client):
    page = client.get("/")
    assert page.status_code == 200 and "Retail Demand Planner" in page.text
    assert "http://" not in page.text.replace("http://www.w3.org", "") and "cdn" not in page.text.lower()
    spec = client.get("/openapi.json").json()
    assert {"/health", "/stores-items", "/forecast", "/history", "/metrics", "/datasets"} <= set(spec["paths"])
    assert client.get("/docs").status_code == 200


def test_docs_page_uses_only_local_assets(client):
    page = client.get("/docs")
    assert page.status_code == 200
    assert "/swagger-assets/swagger-ui-bundle.js" in page.text
    assert "http://" not in page.text and "https://" not in page.text
    assert client.get("/swagger-assets/swagger-ui-bundle.js").status_code == 200
    assert client.get("/swagger-assets/swagger-ui.css").status_code == 200
    assert client.get("/openapi.json").json()["openapi"].startswith("3.0")


def test_dashboard_page_has_no_external_resources(client):
    html = client.get("/").text
    for needle in ("src=\"http", "href=\"http", "//cdn", "@import"):
        assert needle not in html
