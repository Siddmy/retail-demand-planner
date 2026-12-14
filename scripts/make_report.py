"""Build the result tables from the metrics JSON files.

Usage: python scripts/make_report.py
Writes docs/RESULTS.md and refreshes the block between the RESULTS markers in
README.md. No number in those tables is typed by hand.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TITLES = {"synthetic": "Synthetic stores (sales equal demand)", "real": "Real benchmark: UCI Online Retail II (recorded sales)"}
SEG_NAMES = {"location": "Location", "item": "Item", "promo_flag": "Promotion", "weekday": "Weekday", "tier": "Volume tier"}


def pct(v: float, d: int = 1) -> str:
    return f"{100 * v:.{d}f}%"


def signed(v: float, d: int = 1) -> str:
    return f"{100 * v:+.{d}f}%"


def model_table(m: dict) -> str:
    lines = [
        "| Model | Type | CV WAPE | CV quantile loss | Test WAPE | Test MAE | Test bias | Test quantile loss | 80% coverage |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in m["model_table"]:
        name = f"**{r['model']}** (selected)" if r["model"] == m["selected_model"] else r["model"]
        if r["model"] == m["policy_baseline"]:
            name += " (policy baseline)"
        lines.append(
            f"| {name} | {r['kind']} | {pct(r['cv_wape'])} | {r['cv_qloss']:.4f} | {pct(r['test_wape'])} | {r['test_mae']:.2f} | {signed(r['test_bias'])} | {r['test_qloss']:.4f} | {pct(r['test_coverage'])} |"
        )
    return "\n".join(lines)


def cost_table(m: dict) -> str:
    lines = [
        "| Shortage : overstock | Target quantile | Policy forecast | Total cost (cost units) | vs baseline policy | Fill rate | Stockout days |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for c in m["cost_simulation"]:
        name = f"**{c['model']}**" if c["model"] == m["selected_model"] else c["model"]
        lines.append(
            f"| {c['ratio']} | {pct(c['target_quantile'], 0)} | {name} | {c['total_cost']:,.0f} | {c['cost_vs_policy_baseline_pct']:+.1f}% | {pct(c['fill_rate'])} | {pct(c['stockout_day_rate'])} |"
        )
    return "\n".join(lines)


def segment_table(m: dict, seg: str, limit: int | None = None) -> str:
    rows = m["segments"][seg]
    if limit:
        rows = sorted(rows, key=lambda r: r["baseline_wape"] - r["wape"])[:limit]
    lines = [f"| {SEG_NAMES[seg]} | Series-days | Mean units | Model WAPE | Baseline WAPE | Bias | 80% coverage |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r['value']} | {r['n']:,} | {r['mean_units']:.1f} | {pct(r['wape'])} | {pct(r['baseline_wape'])} | {signed(r['bias'])} | {pct(r['coverage'])} |")
    return "\n".join(lines)


def block_table(m: dict) -> str:
    lines = ["| Test block | Dates | Series-days | Model WAPE | Baseline WAPE | Bias | 80% coverage |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for b in m["selected_blocks"]:
        lines.append(f"| {b['block']} | {b['start']} to {b['end']} | {b['n']:,} | {pct(b['wape'])} | {pct(b['baseline_wape'])} | {signed(b['bias'])} | {pct(b['coverage'])} |")
    return "\n".join(lines)


def failure_tables(m: dict, top: int = 8) -> str:
    f = m["failure_cases"]
    out = [
        f"The selected model has a higher WAPE than the baseline on **{f['n_series_model_loses']} of {f['n_series']}** series and a larger absolute error on **{pct(f['share_days_model_loses'])}** of test series-days.",
        "",
    ]
    series = f["series"] or f["closest_series"]
    out.append("Series where the model loses to the baseline:" if f["series"] else "No series loses over the whole test period; these have the smallest model advantage:")
    out += ["", "| Location | Item | Model WAPE | Baseline WAPE | Gap (pts) | Mean units |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for s in series[:top]:
        out.append(f"| {s['location']} | {s['item']} | {pct(s['model_wape'])} | {pct(s['baseline_wape'])} | {100 * s['gap']:+.1f} | {s['mean_units']:.1f} |")
    out += ["", "Single days with the largest extra absolute error versus the baseline:", "", "| Date | Location | Item | Units | Promo | Model forecast | Baseline forecast | Extra abs. error |", "| --- | --- | --- | ---: | :---: | ---: | ---: | ---: |"]
    for d in f["days"][:top]:
        out.append(f"| {d['date']} | {d['location']} | {d['item']} | {d['units']} | {'yes' if d['promo'] else 'no'} | {d['model_forecast']:.1f} | {d['baseline_forecast']:.1f} | +{d['extra_abs_error']:.1f} |")
    return "\n".join(out)


def explain_table(m: dict) -> str:
    e = m.get("explainability")
    if not e:
        return "Explainability was not run for this data set."
    lines = [f"Method: {e['method']}, {e['n_rows']:,} test rows, LightGBM model of the last test block.", "", "| Feature | Mean abs. SHAP |", "| --- | ---: |"]
    lines += [f"| {t['feature']} | {t['importance']:.4f} |" for t in e["top_features"]]
    return "\n".join(lines)


def dataset_section(name: str, m: dict) -> str:
    sel = next(r for r in m["model_table"] if r["model"] == m["selected_model"])
    base = next(r for r in m["model_table"] if r["model"] == m["policy_baseline"])
    s = m["splits"]
    parts = [
        f"## {TITLES[name]}",
        "",
        f"- Data: {m['data']['series']} series, {m['data']['first_date']} to {m['data']['last_date']}; {m['data']['train_rows_before_test']:,} usable series-days before the test period; "
        f"{m['data']['test_rows_scored']:,} test series-days scored ({m['data']['closed_days_excluded_from_scoring']:,} closed series-days excluded).",
        f"- Validation folds (tuning and selection): {'; '.join(f['start'] + ' to ' + f['end'] for f in s['cv'])}.",
        f"- Frozen test blocks (forecast origins): {'; '.join(f['start'] + ' to ' + f['end'] for f in s['test'])}.",
        f"- Selected model: **{m['selected_model']}** ({m['selection_rule']}).",
        f"- Selected model vs policy baseline `{m['policy_baseline']}` on the test period: WAPE {pct(sel['test_wape'])} vs {pct(base['test_wape'])}, quantile loss {sel['test_qloss']:.4f} vs {base['test_qloss']:.4f}, bias {signed(sel['test_bias'])}, 80% interval coverage {pct(sel['test_coverage'])}.",
    ]
    if "oracle_true_mean" in m:
        parts.append(f"- Noise floor: forecasting with the simulator's true mean gives WAPE {pct(m['oracle_true_mean']['wape'])} on the same test rows; no model can beat that on average.")
    parts += [
        f"- Experiment tracking: {m['tracking_backend']}. Run time {m['runtime_seconds']:.0f} s.",
        "",
        "### Models vs baselines",
        "",
        model_table(m),
        "",
        "CV columns are means over the validation folds; quantile loss is the mean pinball loss at the 10/50/75/90% quantiles divided by total units (lower is better). Bias is (forecast - actual) / actual over the whole period.",
        "",
        "### Selected model by test block",
        "",
        block_table(m),
        "",
        "### Interval coverage and error by segment (selected model, nominal 80%)",
        "",
        segment_table(m, "tier"),
        "",
        segment_table(m, "location"),
        "",
        segment_table(m, "promo_flag"),
        "",
        segment_table(m, "weekday"),
        "",
        ("Items (all):" if len(m["segments"]["item"]) <= 12 else "Items (the 10 where the model does worst relative to the baseline):"),
        "",
        segment_table(m, "item", None if len(m["segments"]["item"]) <= 12 else 10),
        "",
        "### Replenishment simulation (assumed costs, not business savings)",
        "",
        "Each day is independent: stock target = calibrated demand quantile Cu/(Cu+Co), rounded up; cost = Cu x units short + Co x units left over, with Co = 1. No carry-over stock, lead time or shelf life.",
        "",
        cost_table(m),
        "",
        "### Where the model loses",
        "",
        failure_tables(m),
        "",
        "### Feature attribution",
        "",
        explain_table(m),
        "",
    ]
    return "\n".join(parts)


def headline(name: str, m: dict) -> str:
    sel = next(r for r in m["model_table"] if r["model"] == m["selected_model"])
    base = next(r for r in m["model_table"] if r["model"] == m["policy_baseline"])
    costs = {c["ratio"]: c for c in m["cost_simulation"] if c["model"] == m["selected_model"]}
    return (
        f"| {TITLES[name]} | {m['selected_model']} | {pct(sel['test_wape'])} | {pct(base['test_wape'])} | {signed(sel['test_bias'])} | {sel['test_qloss']:.4f} | {base['test_qloss']:.4f} | "
        f"{pct(sel['test_coverage'])} | {costs['1:1']['cost_vs_policy_baseline_pct']:+.1f}% | {costs['3:1']['cost_vs_policy_baseline_pct']:+.1f}% |"
    )


def main() -> None:
    metrics = {}
    for name in TITLES:
        path = ROOT / "artifacts" / name / "metrics.json"
        if path.exists():
            metrics[name] = json.loads(path.read_text())
    head = [
        "| Data set | Selected model | Test WAPE | Baseline WAPE | Test bias | Quantile loss | Baseline quantile loss | 80% interval coverage | Simulated cost 1:1 vs baseline | Simulated cost 3:1 vs baseline |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ] + [headline(n, m) for n, m in metrics.items()]
    summary = "\n".join(head)
    body = ["# Results", "", "Generated by `python scripts/make_report.py` from `artifacts/*/metrics.json`. The two data sets are run, stored and reported separately.", "", "## Headline (frozen test period)", "", summary, "",
            "Baseline = rolling mean of the same weekday over the last 4 weeks. Simulated cost uses assumed unit costs and is not a business saving.", ""]
    body += [dataset_section(n, m) for n, m in metrics.items()]
    (ROOT / "docs" / "RESULTS.md").write_text("\n".join(body))
    readme = ROOT / "README.md"
    if readme.exists():
        block = "<!-- RESULTS:START -->\n" + summary + "\n\n" + "\n\n".join(f"**{TITLES[n]}**\n\n{model_table(m)}" for n, m in metrics.items()) + "\n<!-- RESULTS:END -->"
        text = readme.read_text()
        new = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", lambda _: block, text, flags=re.S)
        readme.write_text(new)
    print(f"wrote docs/RESULTS.md for {list(metrics)}")


if __name__ == "__main__":
    main()
