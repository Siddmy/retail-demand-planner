"""Exploratory analysis for both data sets.

Usage: python scripts/eda.py
Writes figures to docs/figures/, numbers to docs/eda_stats.json and the
written findings to docs/EDA.md. Every number in EDA.md is computed here.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "figures"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "processed" / f"{name}_daily.csv", parse_dates=["date"], dtype={"item": str})
    df["weekday"] = df["date"].dt.day_name()
    return df


def acf(x: np.ndarray, lag: int) -> float:
    x = x - x.mean()
    denom = (x * x).sum()
    return float((x[lag:] * x[:-lag]).sum() / denom) if denom > 0 else float("nan")


def common_stats(df: pd.DataFrame) -> dict:
    op = df[df["closed"] == 0]
    per = op.groupby(["location", "item"])["units"]
    mean, var = per.mean(), per.var()
    wd = op.groupby("weekday")["units"].mean().reindex(DAYS)
    acfs = {lag: float(np.nanmean([acf(g.to_numpy(float), lag) for _, g in per])) for lag in (1, 7, 14)}
    top1 = op["units"].sort_values(ascending=False)
    return {
        "series": int(per.ngroups),
        "first_date": str(df["date"].min().date()),
        "last_date": str(df["date"].max().date()),
        "days": int(df["date"].nunique()),
        "open_series_days": int(len(op)),
        "total_units": int(op["units"].sum()),
        "zero_share_open_days": float((op["units"] == 0).mean()),
        "series_mean_min": float(mean.min()),
        "series_mean_median": float(mean.median()),
        "series_mean_max": float(mean.max()),
        "median_variance_to_mean": float((var / mean).median()),
        "weekday_mean_units": {k: (None if pd.isna(v) else float(v)) for k, v in wd.items()},
        "mean_acf": acfs,
        "share_units_in_top_1pct_series_days": float(top1.head(max(1, len(top1) // 100)).sum() / top1.sum()),
        "max_units_one_series_day": int(op["units"].max()),
    }


def fig_overview(df: pd.DataFrame, name: str, title: str) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5))
    total = df.groupby("date")["units"].sum()
    ax[0, 0].plot(total.index, total.values, lw=0.6, color="#9aa7b8", label="daily")
    ax[0, 0].plot(total.index, total.rolling(28, min_periods=14).mean(), color="#1f6feb", label="28-day mean")
    ax[0, 0].set_title(f"{title}: total units per day")
    ax[0, 0].legend(frameon=False)
    ax[0, 0].tick_params(axis="x", labelsize=7, rotation=25)
    op = df[df["closed"] == 0]
    wd = op.groupby("weekday")["units"].mean().reindex(DAYS)
    ax[0, 1].bar([d[:3] for d in DAYS], wd.fillna(0).values, color="#1f6feb")
    ax[0, 1].set_title("Mean units per series-day by weekday (open days)")
    per = op.groupby(["location", "item"])["units"].agg(["mean", "var"])
    ax[1, 0].scatter(per["mean"], per["var"], s=14, color="#17202e")
    lim = [per["mean"].min() * 0.8, per["mean"].max() * 1.2]
    ax[1, 0].plot(lim, lim, "--", color="#c0392b", lw=1, label="variance = mean (Poisson)")
    ax[1, 0].set_xscale("log")
    ax[1, 0].set_yscale("log")
    ax[1, 0].set_xlabel("series mean")
    ax[1, 0].set_ylabel("series variance")
    ax[1, 0].set_title("Over-dispersion per series")
    ax[1, 0].legend(frameon=False)
    month = op.assign(month=op["date"].dt.month).groupby("month")["units"].mean()
    ax[1, 1].bar(month.index, month.values, color="#1a7f4b")
    ax[1, 1].set_title("Mean units per series-day by calendar month")
    ax[1, 1].set_xticks(range(1, 13))
    fig.tight_layout()
    fig.savefig(FIG / f"{name}_overview.png")
    plt.close(fig)


def synthetic_extra(df: pd.DataFrame) -> dict:
    df = df.assign(dow=df["date"].dt.day_of_week, month=df["date"].dt.month)
    cell = df.groupby(["location", "item", "month", "dow", "promo"])["units"].mean().unstack("promo").dropna()
    lift = (cell[1] / cell[0].replace(0, np.nan)).groupby("item").median()
    seas = df.groupby(["item", "month"])["units"].mean().unstack("month")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].bar(lift.index, lift.values, color="#f3b340")
    ax[0].axhline(1, color="#17202e", lw=0.8)
    ax[0].set_title("Median promo lift (same series, month and weekday)")
    ax[0].tick_params(axis="x", rotation=30)
    for item, row in seas.iterrows():
        ax[1].plot(row.index, row.values / row.mean(), label=item)
    ax[1].set_title("Monthly seasonality index by item")
    ax[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "synthetic_promo_seasonality.png")
    plt.close(fig)
    return {
        "promo_day_share": float(df["promo"].mean()),
        "median_promo_lift_by_item": {k: float(v) for k, v in lift.items()},
        "seasonality_peak_to_trough_by_item": {k: float(v) for k, v in (seas.max(axis=1) / seas.min(axis=1)).items()},
        "first_vs_second_year_mean_ratio_by_item": {
            k: float(v) for k, v in (df[df["date"].dt.year == 2025].groupby("item")["units"].mean() / df[df["date"].dt.year == 2024].groupby("item")["units"].mean()).items()
        },
    }


def real_extra(df: pd.DataFrame) -> dict:
    audit = json.loads((ROOT / "data" / "processed" / "real_cleaning_audit.json").read_text())
    steps = audit["cleaning"]["steps"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].barh([s["step"] for s in steps][::-1], [s["rows_removed"] for s in steps][::-1], color="#c0392b")
    ax[0].set_title(f"Rows removed per cleaning step (raw rows {audit['cleaning']['raw_rows']:,})")
    op = df[df["closed"] == 0]
    zero = op.groupby(["location", "item"])["units"].apply(lambda s: (s == 0).mean()).reset_index()
    for loc, part in zero.groupby("location"):
        ax[1].hist(part["units"], bins=15, alpha=0.7, label=loc)
    ax[1].set_title("Share of zero-sales open days per series")
    ax[1].legend(frameon=False)
    closed = df.drop_duplicates("date").set_index("date")["closed"]
    by_month = closed.groupby(closed.index.to_period("M")).sum()
    ax[2].bar(by_month.index.astype(str), by_month.values, color="#5d6b7e")
    ax[2].set_title("Closed days per month (no transactions at all)")
    ax[2].tick_params(axis="x", rotation=90, labelsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "real_cleaning_zeros_closed.png")
    plt.close(fig)
    uk = op[op["location"] == "UK"]
    big = uk.groupby("item")["units"].apply(lambda s: float(s.max() / max(s.median(), 1)))
    loc = op.groupby("location")["units"].agg(["sum", "mean"])
    cal = df.drop_duplicates("date")
    sat = cal[cal["date"].dt.day_of_week == 5]
    return {
        "saturdays_total": int(len(sat)),
        "saturdays_closed": int(sat["closed"].sum()),
        "closed_days_in_file": int(cal["closed"].sum()),
        "audit": audit,
        "units_share_by_location": {k: float(v) for k, v in (loc["sum"] / loc["sum"].sum()).items()},
        "zero_share_by_location": {k: float(v) for k, v in op.groupby("location")["units"].apply(lambda s: (s == 0).mean()).items()},
        "series_by_location": {k: int(v) for k, v in op.groupby("location")["item"].nunique().items()},
        "median_ratio_max_day_to_median_day_uk": float(big.median()),
        "nov_vs_rest_mean_ratio": float(op[op["date"].dt.month == 11]["units"].mean() / op[op["date"].dt.month != 11]["units"].mean()),
    }


def write_markdown(stats: dict) -> None:
    s, r = stats["synthetic"], stats["real"]
    a = r["audit"]["cleaning"]
    g = r["audit"]["aggregation"]

    def wd_line(d: dict) -> str:
        return ", ".join(f"{k[:3]} {v:.1f}" for k, v in d.items() if v is not None)

    step_rows = "\n".join(f"| {x['step']} | {x['rows_before']:,} | {x['rows_removed']:,} | {x['rows_after']:,} |" for x in a["steps"])
    lift = ", ".join(f"{k} ×{v:.2f}" for k, v in s["median_promo_lift_by_item"].items())
    peak = ", ".join(f"{k} {v:.1f}×" for k, v in s["seasonality_peak_to_trough_by_item"].items())
    trend = ", ".join(f"{k} {v:.2f}" for k, v in s["first_vs_second_year_mean_ratio_by_item"].items())
    md = f"""# Exploratory data analysis

Generated by `python scripts/eda.py`. All numbers below are computed by that script
(`docs/eda_stats.json`); figures are in `docs/figures/`.

## 1. Synthetic stores (simulator: sales equal demand)

![overview](figures/synthetic_overview.png)
![promotions and seasonality](figures/synthetic_promo_seasonality.png)

- **Size.** {s['series']} series ({s['first_date']} to {s['last_date']}, {s['days']} days), {s['total_units']:,} units in total, no closed days.
- **Volume spread.** Series means range from {s['series_mean_min']:.1f} to {s['series_mean_max']:.1f} units/day (median {s['series_mean_median']:.1f}); {s['zero_share_open_days']:.1%} of series-days are zero.
- **Weekday pattern.** Mean units per series-day: {wd_line(s['weekday_mean_units'])}.
- **Noise.** Median variance-to-mean ratio is {s['median_variance_to_mean']:.1f} (Poisson would be 1.0), so count models need to tolerate over-dispersion.
- **Promotions.** {s['promo_day_share']:.1%} of series-days are planned promotion days. Median lift inside the same series, month and weekday: {lift}.
- **Seasonality.** Peak month / trough month of mean units: {peak}.
- **Trend.** 2025 mean / 2024 mean: {trend}.
- **Memory in the series.** Mean autocorrelation: lag 1 = {s['mean_acf'][1]:.2f}, lag 7 = {s['mean_acf'][7]:.2f}, lag 14 = {s['mean_acf'][14]:.2f}.
- **Tail.** The top 1% of series-days hold {s['share_units_in_top_1pct_series_days']:.1%} of units.

What this means for modelling: weekday, promotion flag, annual position and recent level should carry most of the signal; the remaining noise is negative-binomial and cannot be forecast.

## 2. Real benchmark: UCI Online Retail II (recorded sales)

Source: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (CC BY 4.0).

### Cleaning audit (row counts from `data/processed/real_cleaning_audit.json`)

Workbook sheets: {", ".join(f"{k}: {v:,} rows" for k, v in r['audit']['rows_per_sheet'].items())}.

| Step (applied in this order) | Rows before | Rows removed | Rows after |
| --- | ---: | ---: | ---: |
{step_rows}

- **Cancellations and returns.** Invoices starting with `C` are removed, not netted against earlier sales: a return usually lands days after the sale, so netting would push some days below zero and distort the daily series. The target is therefore *gross recorded sales*.
- **Other non-positive quantities.** Rows with quantity <= 0 outside `C` invoices (stock write-offs and adjustments) are removed.
- **Non-product codes.** Stock codes that are not five digits plus up to two letters are removed. The most frequent removed codes: {", ".join(f"{c} ({n:,})" for c, n in a['top_removed_non_product_codes'][:8])}.
- **Prices.** Rows with price <= 0 are removed.
- **Duplicates.** Exact duplicate rows are removed. The two workbook sheets overlap from {a['sheet_overlap']['first_date']} to {a['sheet_overlap']['last_date']} ({", ".join(f"{v:,} rows in {k}" for k, v in a['sheet_overlap']['rows_per_sheet'].items())}), which is the main source of duplicates; identical repeated lines inside an invoice are also dropped, which may remove a small number of genuine repeats.
- **Missing customer id.** {a['kept_rows_with_missing_customer_id']:,} kept rows have no customer id. They are kept, because the units were sold and the forecast does not use customer identity.
- **Rows kept:** {a['rows_kept']:,} ({a['units_kept']:,.0f} units), {a['first_timestamp']} to {a['last_timestamp']}.

### Calendar and aggregation

![cleaning, zeros, closed days](figures/real_cleaning_zeros_closed.png)

- **Closed days.** {r['closed_days_in_file']} of {g['calendar_days']} calendar days in the daily file have no transaction at all: {r['saturdays_closed']} of the {r['saturdays_total']} Saturdays (the business traded on only {r['saturdays_total'] - r['saturdays_closed']} Saturday) and {r['closed_days_in_file'] - r['saturdays_closed']} other days, which are holiday shutdowns (Christmas to New Year, Easter, bank holidays). These days are flagged `closed`, kept in the calendar with zero units, and excluded from training and scoring. The closure calendar is treated as known in advance.
- **Partial last day.** {('The final day ' + g['dropped_partial_last_day'] + ' stops at ' + a['last_timestamp'][11:16] + ' and is dropped.') if g['dropped_partial_last_day'] else 'No partial day was dropped.'}
- **Items.** Top {g['top_n_requested']} stock codes by {g['selection_rule']}. Using only pre-test dates means the test period does not influence which series exist.
- **Locations.** Country is grouped to `UK` and `REST` (all other countries). {g['series_kept']} series are kept ({", ".join(f"{k}: {v}" for k, v in r['series_by_location'].items())}); {g['series_dropped_below_min_selling_days']} location-item pairs with fewer than {g['min_selling_days']} selling days before the test period are dropped.
- **Explicit zeros.** Every kept series has a row for every day from {g['first_date']} to {g['last_date']} ({g['calendar_days']} days); days without a sale are written as 0 ({g['zero_rows_filled']:,} zero rows in total, {g['share_zero_rows_on_open_days']:.1%} of open-day rows).

### What the daily series look like

![overview](figures/real_overview.png)

- **Size.** {r['series']} series, {r['open_series_days']:,} open series-days, {r['total_units']:,} units.
- **Location mix.** Share of units: {", ".join(f"{k} {v:.1%}" for k, v in r['units_share_by_location'].items())}. Zero-sales share on open days: {", ".join(f"{k} {v:.1%}" for k, v in r['zero_share_by_location'].items())}.
- **Weekday pattern.** Mean units per series-day: {wd_line(r['weekday_mean_units'])}.
- **Very heavy tail.** Median variance-to-mean ratio is {r['median_variance_to_mean']:.0f}. The top 1% of series-days hold {r['share_units_in_top_1pct_series_days']:.1%} of all units; the largest single series-day is {r['max_units_one_series_day']:,} units. For UK series the busiest day is a median {r['median_ratio_max_day_to_median_day_uk']:.0f} times the typical (median) day. Many customers are wholesalers, so single bulk orders dominate daily totals.
- **Weak memory.** Mean autocorrelation: lag 1 = {r['mean_acf'][1]:.2f}, lag 7 = {r['mean_acf'][7]:.2f}, lag 14 = {r['mean_acf'][14]:.2f}.
- **Season.** November mean units per series-day are {r['nov_vs_rest_mean_ratio']:.2f} times the mean of the other months (pre-Christmas gift trade); the test period ({g['last_date']} backwards 84 days) sits inside this peak.

What this means for modelling: daily item-level sales here are mostly irregular bulk orders. Absolute-error metrics will be large for every method, the mean and the median of a day's sales are far apart, and a forecast that minimises absolute error will sit well below the mean. The decision-relevant output is the calibrated quantile, not the point forecast.

### Stockout bias

Transactions only show what was sold. If an item was out of stock, the unmet demand left no record, so *recorded sales* understate demand on those days and a model trained on them inherits that downward bias. The data set has no inventory or availability field, so this cannot be corrected here; zero-sales days are a mix of "no demand" and "nothing to sell".
"""
    (ROOT / "docs" / "EDA.md").write_text(md)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    stats = {}
    syn = load("synthetic")
    fig_overview(syn, "synthetic", "Synthetic")
    stats["synthetic"] = {**common_stats(syn), **synthetic_extra(syn)}
    del syn
    real = load("real")
    fig_overview(real, "real", "Online Retail II (top items)")
    stats["real"] = {**common_stats(real), **real_extra(real)}
    (ROOT / "docs" / "eda_stats.json").write_text(json.dumps(stats, indent=1, default=str))
    stats = json.loads((ROOT / "docs" / "eda_stats.json").read_text(), object_hook=lambda d: {(int(k) if k.isdigit() else k): v for k, v in d.items()})
    write_markdown(stats)
    print("wrote docs/EDA.md, docs/eda_stats.json and", len(list(FIG.glob("*overview.png"))) + 2, "figures")


if __name__ == "__main__":
    main()
