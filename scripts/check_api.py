"""Call every endpoint of a running service, check the status codes and
write the results to docs/api_check.json. With --readme, also refresh the
curl examples in README.md from the real responses.

Usage: python scripts/check_api.py --base http://127.0.0.1:8000 [--readme]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--readme", action="store_true")
    args = ap.parse_args()
    base = args.base.rstrip("/")
    results = []

    def call(name, method, path, expect, **kw):
        r = requests.request(method, base + path, timeout=30, **kw)
        ok = r.status_code == expect
        body = r.json() if "json" in r.headers.get("content-type", "") else None
        results.append({"check": name, "method": method, "path": path, "expected": expect, "status": r.status_code, "ok": ok})
        print(("PASS" if ok else "FAIL"), r.status_code, method, path, "-", name)
        return r, body

    _, health = call("health", "GET", "/health", 200)
    _, datasets = call("datasets", "GET", "/datasets", 200)
    call("dashboard page", "GET", "/", 200)
    call("interactive docs", "GET", "/docs", 200)
    call("docs assets served locally", "GET", "/swagger-assets/swagger-ui-bundle.js", 200)
    call("openapi schema", "GET", "/openapi.json", 200)
    call("unknown dataset", "GET", "/stores-items?dataset=nope", 404)
    examples = {}
    for ds in health["datasets"]:
        _, meta = call(f"{ds}: stores-items", "GET", f"/stores-items?dataset={ds}", 200)
        loc = meta["locations"][0]
        item = meta["items_by_location"][loc][0]["item"]
        q = f"dataset={ds}&location={loc}&item={item}"
        _, hist = call(f"{ds}: history", "GET", f"/history?{q}", 200)
        test_rows = [r for r in hist["rows"] if r["date"] >= meta["test_start"]]
        open_rows = [r for r in test_rows if not r["closed"]]
        day = open_rows[len(open_rows) // 2]["date"]
        r, fc = call(f"{ds}: forecast GET", "GET", f"/forecast?{q}&date={day}&on_hand=5&shortage_cost=3&overstock_cost=1", 200)
        payload = {"dataset": ds, "location": loc, "item": item, "date": day, "on_hand": 5, "shortage_cost": 3, "overstock_cost": 1}
        _, fc2 = call(f"{ds}: forecast POST", "POST", "/forecast", 200, json=payload)
        results.append({"check": f"{ds}: GET and POST forecast agree", "ok": fc == fc2})
        results.append({"check": f"{ds}: order = max(target - on_hand, 0)", "ok": fc["order_quantity"] == max(fc["stock_target"] - 5, 0)})
        results.append({"check": f"{ds}: interval contains point forecast", "ok": fc["interval_low"] <= fc["point_forecast"] <= fc["interval_high"]})
        for m in meta["models"]:
            call(f"{ds}: forecast with model {m}", "GET", f"/forecast?{q}&date={day}&model={m}", 200)
        results.append({"check": f"{ds}: history covers the test period", "ok": hist["test_start"] == meta["test_start"] and test_rows[-1]["date"] == meta["test_end"]})
        _, met = call(f"{ds}: metrics", "GET", f"/metrics?dataset={ds}", 200)
        results.append({"check": f"{ds}: metrics names a selected model", "ok": met["selected_model"] in meta["models"]})
        call(f"{ds}: date before the test period", "GET", f"/forecast?{q}&date=2001-01-01", 422)
        call(f"{ds}: malformed date", "GET", f"/forecast?{q}&date=tomorrow", 422)
        call(f"{ds}: negative on_hand", "GET", f"/forecast?{q}&date={day}&on_hand=-1", 422)
        call(f"{ds}: zero shortage cost", "POST", "/forecast", 422, json={**payload, "shortage_cost": 0})
        call(f"{ds}: unknown model", "GET", f"/forecast?{q}&date={day}&model=prophet", 422)
        call(f"{ds}: unknown location", "GET", f"/forecast?dataset={ds}&location=Mars&item={item}&date={day}", 404)
        call(f"{ds}: unknown item", "GET", f"/forecast?dataset={ds}&location={loc}&item=nope&date={day}", 404)
        call(f"{ds}: missing field", "POST", "/forecast", 422, json={"dataset": ds})
        closed = [r for r in test_rows if r["closed"]]
        if closed:
            _, c = call(f"{ds}: closed day", "GET", f"/forecast?{q}&date={closed[0]['date']}", 200)
            results.append({"check": f"{ds}: closed day recommends no stock", "ok": c["closed_day"] is True and c["stock_target"] == 0 and c["order_quantity"] == 0})
        examples[ds] = (f"/forecast?{q}&date={day}&on_hand=5&shortage_cost=3&overstock_cost=1", fc, payload)

    for r in results:
        if "status" not in r:
            print("PASS" if r["ok"] else "FAIL", r["check"])
    n_ok = sum(r["ok"] for r in results)
    out = ROOT / "docs" / "api_check.json"
    out.write_text(json.dumps({"passed": n_ok, "total": len(results), "results": results}, indent=1) + "\n")
    print(f"{n_ok}/{len(results)} API checks passed -> {out.relative_to(ROOT)}")

    if args.readme:
        ds = "synthetic" if "synthetic" in examples else next(iter(examples))
        path, fc, payload = examples[ds]
        bad = requests.get(base + path.replace("on_hand=5", "on_hand=-1"), timeout=30)
        block = "\n".join([
            "<!-- API:START -->",
            "```bash",
            "curl -s http://127.0.0.1:8000/health",
            "```",
            "```json",
            json.dumps(health),
            "```",
            "```bash",
            f'curl -s "http://127.0.0.1:8000{path}"',
            "```",
            "```json",
            json.dumps(fc, indent=2),
            "```",
            "```bash",
            "curl -s -X POST http://127.0.0.1:8000/forecast -H 'Content-Type: application/json' \\",
            f"  -d '{json.dumps(payload)}'",
            "```",
            "returns the same body. Invalid input gives a clear 4xx error, for example `on_hand=-1`:",
            "```json",
            json.dumps(bad.json()),
            "```",
            f"(HTTP {bad.status_code}). Unknown data sets, locations and items return 404; a date outside the held-out period or an unknown model returns 422.",
            "<!-- API:END -->",
        ])
        readme = ROOT / "README.md"
        readme.write_text(re.sub(r"<!-- API:START -->.*<!-- API:END -->", lambda _: block, readme.read_text(), flags=re.S))
        print("updated README.md API examples")
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
