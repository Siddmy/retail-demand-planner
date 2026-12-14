"""Drive the running dashboard with Playwright, exercise every control and save screenshots.

Usage:
    make serve                       # in one terminal
    python scripts/take_screenshots.py [--base http://127.0.0.1:8000]

Environment:
    CHROMIUM_PATH   optional path to a Chromium binary (otherwise Playwright's own)
    RELAY=1         fetch every browser request from this process and hand the
                    response to the page. Needed only when the browser cannot open
                    loopback sockets itself; the pages and
                    data still come from the running server.

The script fails (non-zero exit) if any control does not change the page the
way it should, so it doubles as an end-to-end UI check. Results are written to
docs/screenshots/ui_check.json.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
checks: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    checks.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f" - {detail}" if detail else ""), flush=True)


def relay(route) -> None:
    req = route.request
    try:
        data = req.post_data.encode() if req.post_data else None
        with urllib.request.urlopen(urllib.request.Request(req.url, data=data, method=req.method), timeout=20) as r:
            route.fulfill(status=r.status, headers={"content-type": r.headers.get("content-type", "text/plain")}, body=r.read())
    except urllib.error.HTTPError as e:
        route.fulfill(status=e.code, headers={"content-type": e.headers.get("content-type", "application/json")}, body=e.read())


def text(page: Page, sel: str) -> str:
    return page.inner_text(sel).strip()


def settle(page: Page) -> None:
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(250)


def fits(page: Page) -> bool:
    """True when the page and the tab panel have no horizontal overflow."""
    return page.evaluate(
        "() => document.documentElement.scrollWidth <= document.documentElement.clientWidth + 1"
        " && document.getElementById('panel').scrollWidth <= document.getElementById('panel').clientWidth + 1"
        " && [...document.querySelectorAll('#panel .scroll')].every(e => e.scrollWidth <= e.clientWidth + 1)"
    )


def shot(page: Page, name: str, full: bool = False) -> None:
    page.screenshot(path=str(OUT / name), full_page=full)
    print("saved", name, flush=True)


def run_dataset(page: Page, dataset: str, prefix: str) -> None:
    page.select_option("#dataset", dataset)
    settle(page)
    check(f"{dataset}: banner says replay of held-out backtest", "held-out backtest" in text(page, "#banner"))
    check(f"{dataset}: five KPI tiles", page.locator("#kpis .kpi").count() == 5)
    check(f"{dataset}: chart has a forecast line", (page.get_attribute("#line-fc", "d") or "").startswith("M"))
    check(f"{dataset}: order quantity is a number", text(page, "#r-order").replace(",", "").isdigit(), text(page, "#r-order"))
    page.evaluate("window.scrollTo(0, 0)")
    shot(page, f"{prefix}_01_overview.png")

    # location and item selectors
    locations = page.eval_on_selector_all("#location option", "els => els.map(e => e.value)")
    start_location = page.input_value("#location")
    other = next(loc for loc in locations if loc != start_location)
    title0 = text(page, "#chart-title")
    page.select_option("#location", other)
    settle(page)
    check(f"{dataset}: location selector changes the series", text(page, "#chart-title") != title0 and other.lower() in text(page, "#chart-title").lower(), text(page, "#chart-title"))
    items = page.eval_on_selector_all("#item option", "els => els.map(e => e.value)")
    title1 = text(page, "#chart-title")
    page.select_option("#item", items[min(2, len(items) - 1)])
    settle(page)
    check(f"{dataset}: item selector changes the series", text(page, "#chart-title") != title1)
    page.select_option("#location", start_location)
    settle(page)

    # date input and previous / next buttons
    d0 = page.input_value("#date")
    page.click("#next")
    settle(page)
    d1 = page.input_value("#date")
    page.click("#prev")
    page.click("#prev")
    settle(page)
    d2 = page.input_value("#date")
    check(f"{dataset}: next/previous day buttons move the date", d1 > d0 > d2, f"{d2} < {d0} < {d1}")
    lo, hi = page.get_attribute("#date", "min"), page.get_attribute("#date", "max")
    page.fill("#date", hi)
    page.dispatch_event("#date", "change")
    settle(page)
    page.click("#next")
    settle(page)
    check(f"{dataset}: date cannot leave the held-out period", page.input_value("#date") == hi and text(page, "#err") == "")
    mid = sorted([lo, d0, hi])[1]
    page.fill("#date", mid)
    page.dispatch_event("#date", "change")
    settle(page)

    # chart click picks a day inside the test period
    box = page.locator("#chart").bounding_box()
    page.mouse.move(box["x"] + box["width"] * 0.55, box["y"] + box["height"] * 0.5)
    page.wait_for_timeout(150)
    check(f"{dataset}: hover tooltip shows actual and forecast", "actual" in text(page, "#tip"))
    page.mouse.click(box["x"] + box["width"] * 0.9, box["y"] + box["height"] * 0.5)
    settle(page)
    check(f"{dataset}: clicking the chart selects that day", page.input_value("#date") != mid, page.input_value("#date"))
    page.mouse.move(5, 5)

    # baseline toggle
    page.uncheck("#showbase")
    check(f"{dataset}: baseline line can be hidden", page.locator("#line-base").count() == 0)
    page.check("#showbase")
    check(f"{dataset}: baseline line can be shown", page.locator("#line-base").count() == 1)

    # model selector
    page.select_option("#model", "weekday_mean_4w")
    settle(page)
    check(f"{dataset}: model selector switches the forecast (baseline model gives the baseline target)",
          text(page, "#r-target") == text(page, "#r-base") and "weekday_mean_4w" not in text(page, "#err"), f"target {text(page, '#r-target')}")
    page.select_option("#model", page.eval_on_selector("#model", "el => [...el.options].find(o => o.label.includes('selected')).value"))
    settle(page)

    # stock recommendation: cost ratio buttons, cost inputs, on-hand
    targets = {}
    for ratio in ["1:1", "3:1", "9:1"]:
        page.click(f"button.ratio[data-ratio='{ratio}']")
        settle(page)
        targets[ratio] = int(text(page, "#r-target").replace(",", ""))
        check(f"{dataset}: ratio button {ratio} is highlighted", "on" in (page.get_attribute(f"button.ratio[data-ratio='{ratio}']", "class") or ""))
    check(f"{dataset}: stock target rises with the shortage cost", targets["1:1"] <= targets["3:1"] <= targets["9:1"], str(targets))
    check(f"{dataset}: 9:1 shows the 90% quantile", text(page, "#r-tau") == "90%", text(page, "#r-tau"))
    page.fill("#cu", "1")
    page.fill("#co", "4")
    settle(page)
    check(f"{dataset}: cost inputs set the target quantile (1:4 -> 20%)", text(page, "#r-tau") == "20%", text(page, "#r-tau"))
    page.click("button.ratio[data-ratio='3:1']")
    settle(page)
    target = int(text(page, "#r-target").replace(",", ""))
    page.fill("#onhand", "0")
    settle(page)
    check(f"{dataset}: order equals target when nothing is on hand", int(text(page, "#r-order").replace(",", "")) == target)
    page.fill("#onhand", str(target + 5))
    settle(page)
    check(f"{dataset}: order is zero when on hand exceeds the target", text(page, "#r-order") == "0")
    page.fill("#onhand", "-3")
    settle(page)
    check(f"{dataset}: negative on-hand shows a validation message", text(page, "#err") != "" and text(page, "#r-order") == "–", text(page, "#err"))
    page.fill("#onhand", "2")
    page.fill("#cu", "0")
    settle(page)
    check(f"{dataset}: zero shortage cost shows a validation message", "greater than 0" in text(page, "#err"), text(page, "#err"))
    page.locator(".side").screenshot(path=str(OUT / f"{prefix}_02_validation_error.png"))
    page.fill("#onhand", "4")
    page.click("button.ratio[data-ratio='3:1']")
    settle(page)
    check(f"{dataset}: recommendation recovers after fixing the inputs", text(page, "#err") == "" and text(page, "#r-order").replace(",", "").isdigit())
    page.locator(".side").screenshot(path=str(OUT / f"{prefix}_03_stock_recommendation.png"))

    # tabs
    page.click("#tabs button[data-tab='models']")
    check(f"{dataset}: model comparison lists 7 models with one selected", page.locator("#tbl-models tbody tr").count() == 7 and page.locator("#tbl-models tr.sel").count() == 1)
    page.locator("#panel").scroll_into_view_if_needed()
    shot(page, f"{prefix}_04_model_comparison.png", full=True)
    page.click("#tabs button[data-tab='segments']")
    seen = {}
    for seg in ["location", "item", "promo_flag", "weekday", "tier"]:
        page.click(f"#segtabs button[data-seg='{seg}']")
        seen[seg] = page.locator("#tbl-segments tbody tr").count()
    check(f"{dataset}: every segment view has rows", all(v > 0 for v in seen.values()), str(seen))
    widths = {"segments": fits(page)}
    page.locator("#panel").screenshot(path=str(OUT / f"{prefix}_05_segment_errors.png"))
    page.click("#tabs button[data-tab='costs']")
    check(f"{dataset}: cost simulation has 14 rows (7 forecasts x 2 ratios)", page.locator("#tbl-costs tbody tr").count() == 14)
    check(f"{dataset}: cost table states costs are assumed", "assumed costs" in text(page, "#panel"))
    widths["costs"] = fits(page)
    page.locator("#panel").screenshot(path=str(OUT / f"{prefix}_06_cost_simulation.png"))
    page.click("#tabs button[data-tab='failures']")
    n_days = page.locator("#tbl-fail-days tbody tr").count()
    check(f"{dataset}: failure cases list series and days", page.locator("#tbl-fail-series tbody tr").count() > 0 and n_days > 0)
    widths["failures"] = fits(page)
    page.locator("#panel").screenshot(path=str(OUT / f"{prefix}_07_failure_cases.png"))
    row = page.locator("#tbl-fail-days tbody tr").first
    want_date, want_item = row.get_attribute("data-date"), row.get_attribute("data-item")
    row.click()
    settle(page)
    check(f"{dataset}: clicking a failure case opens that series and day", page.input_value("#date") == want_date and page.input_value("#item") == want_item)
    page.wait_for_timeout(900)
    page.evaluate("window.scrollTo(0, 0)")
    shot(page, f"{prefix}_08_failure_case_opened.png")
    page.click("#tabs button[data-tab='setup']")
    check(f"{dataset}: backtest setup lists folds and tracking", "Frozen test blocks" in text(page, "#panel") and "Experiment tracking" in text(page, "#panel"))
    widths["setup"] = fits(page)
    page.locator("#panel").screenshot(path=str(OUT / f"{prefix}_09_backtest_setup.png"))
    page.click("#tabs button[data-tab='models']")
    widths["models"] = fits(page)
    check(f"{dataset}: no tab overflows the page width", all(widths.values()), str(widths))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "status of 4" not in m.text else None)
        if os.environ.get("RELAY") == "1":
            page.route(args.base + "/**", relay)
        page.goto(args.base + "/")
        settle(page)
        datasets = page.eval_on_selector_all("#dataset option", "els => els.map(e => e.value)")
        check("data set selector offers synthetic and real", datasets == ["synthetic", "real"], str(datasets))
        for i, ds in enumerate(datasets, start=1):
            run_dataset(page, ds, f"{i}_{ds}")
        dashboard_errors = list(errors)
        page.goto(args.base + "/docs")
        try:
            page.wait_for_selector(".opblock", timeout=15000)
        except Exception:
            pass  # Swagger UI loads its assets from a CDN; recorded below if unavailable
        docs_ok = page.locator(".opblock").count() > 0
        if docs_ok:
            shot(page, "3_api_docs.png", full=True)
        check("interactive /docs page renders with locally served assets", docs_ok)
        if docs_ok:
            page.click(".opblock-summary-get >> text=/health")
            page.click("button.try-out__btn")
            page.click("button.execute")
            page.wait_for_selector(".responses-table .response .microlight", timeout=15000)
            check("/docs 'Try it out' on /health returns status ok", '"status": "ok"' in page.inner_text(".responses-wrapper"))
            shot(page, "3_api_docs_try_it_out.png")
        page.set_viewport_size({"width": 760, "height": 1000})
        page.goto(args.base + "/")
        settle(page)
        shot(page, "4_narrow_layout.png", full=True)
        browser.close()
    check("no JavaScript errors in the dashboard", not dashboard_errors, "; ".join(dashboard_errors[:3]))
    failed = [c for c in checks if not c["ok"]]
    (OUT / "ui_check.json").write_text(json.dumps({"base": args.base, "relay": os.environ.get("RELAY") == "1", "passed": sum(c["ok"] for c in checks), "total": len(checks), "checks": checks}, indent=1))
    print(f"{sum(c['ok'] for c in checks)}/{len(checks)} UI checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
