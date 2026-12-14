"""Streaming preparation of the UCI Online Retail II benchmark.

Three stages, all low-memory:

1. ``xlsx_to_csv``  - stream both workbook sheets to one CSV (openpyxl read-only).
2. ``clean_rows``   - stream the CSV, apply the cleaning rules, count rows
   before/after every step (the cleaning audit) and write the kept rows.
3. ``build_daily``  - aggregate kept rows to daily units per item and location
   group, pick the top-N items using pre-test data only, and fill missing
   days with explicit zeros.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
PRODUCT_CODE = re.compile(r"^\d{5}[A-Z]{0,2}$")


def xlsx_to_csv(xlsx_path: Path, csv_path: Path) -> dict:
    """Stream every sheet of the workbook into one CSV. Returns rows per sheet."""
    from openpyxl import load_workbook

    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    counts: dict[str, int] = {}
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sheet"] + RAW_COLUMNS)
        for ws in wb.worksheets:
            n = 0
            rows = ws.iter_rows(values_only=True)
            header = [str(h).strip() if h is not None else "" for h in next(rows)]
            if header[: len(RAW_COLUMNS)] != RAW_COLUMNS:
                raise ValueError(f"unexpected header in sheet {ws.title}: {header}")
            for row in rows:
                if row is None or all(v is None for v in row):
                    continue
                vals = list(row[: len(RAW_COLUMNS)])
                if isinstance(vals[4], datetime):
                    vals[4] = vals[4].strftime("%Y-%m-%d %H:%M:%S")
                w.writerow([ws.title] + ["" if v is None else v for v in vals])
                n += 1
            counts[ws.title] = n
    wb.close()
    return counts


def _to_float(text: str) -> float | None:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def clean_rows(raw_csv: Path, clean_csv: Path) -> dict:
    """Apply cleaning rules in a fixed order and return the audit dictionary.

    Order: bad date -> exact duplicate -> cancellation invoice -> non-positive
    quantity -> non-product stock code -> non-positive price. Rows with a
    missing customer id are counted but kept: the units were still sold.
    """
    steps = [
        "missing_or_bad_date",
        "exact_duplicate_row",
        "cancellation_invoice_C",
        "non_positive_quantity",
        "non_product_stock_code",
        "non_positive_price",
    ]
    removed: Counter = Counter()
    removed_codes: Counter = Counter()
    seen: set[bytes] = set()
    total = kept = kept_missing_customer = 0
    units_kept = 0.0
    days_with_rows: Counter = Counter()
    min_ts = max_ts = None
    sheet_days: dict[str, Counter] = {}
    with raw_csv.open(newline="", encoding="utf-8") as fin, clean_csv.open("w", newline="", encoding="utf-8") as fout:
        reader = csv.reader(fin)
        next(reader)
        w = csv.writer(fout)
        w.writerow(["date", "stock_code", "location", "units", "description"])
        for row in reader:
            total += 1
            _sheet, invoice, code, desc, qty_s, ts, price_s, cust, country = row
            try:
                day = datetime.strptime(ts[:10], "%Y-%m-%d").date()
            except ValueError:
                removed[steps[0]] += 1
                continue
            sheet_days.setdefault(_sheet, Counter())[day] += 1
            digest = hashlib.blake2b("\x1f".join(row[1:]).encode(), digest_size=8).digest()
            if digest in seen:
                removed[steps[1]] += 1
                continue
            seen.add(digest)
            if invoice.upper().startswith("C"):
                removed[steps[2]] += 1
                continue
            qty = _to_float(qty_s)
            if qty is None or qty <= 0:
                removed[steps[3]] += 1
                continue
            code = code.strip().upper()
            if not PRODUCT_CODE.match(code):
                removed[steps[4]] += 1
                removed_codes[code] += 1
                continue
            price = _to_float(price_s)
            if price is None or price <= 0:
                removed[steps[5]] += 1
                continue
            kept += 1
            units_kept += qty
            if cust.strip() == "":
                kept_missing_customer += 1
            days_with_rows[day] += 1
            min_ts = ts if min_ts is None or ts < min_ts else min_ts
            max_ts = ts if max_ts is None or ts > max_ts else max_ts
            location = "UK" if country.strip() == "United Kingdom" else "REST"
            w.writerow([day.isoformat(), code, location, int(qty) if qty == int(qty) else qty, desc.strip()])
    audit_steps, remaining = [], total
    for s in steps:
        audit_steps.append({"step": s, "rows_before": remaining, "rows_removed": removed[s], "rows_after": remaining - removed[s]})
        remaining -= removed[s]
    first, last = min(days_with_rows), max(days_with_rows)
    all_days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    missing = [d for d in all_days if d not in days_with_rows]
    sheets = {name: {"first_date": min(c).isoformat(), "last_date": max(c).isoformat(), "rows": sum(c.values())} for name, c in sheet_days.items()}
    shared = set.intersection(*[set(c) for c in sheet_days.values()]) if len(sheet_days) > 1 else set()
    overlap = {
        "first_date": min(shared).isoformat() if shared else None,
        "last_date": max(shared).isoformat() if shared else None,
        "rows_per_sheet": {name: sum(c[d] for d in shared) for name, c in sheet_days.items()},
    }
    return {
        "sheets": sheets,
        "sheet_overlap": overlap,
        "raw_rows": total,
        "steps": audit_steps,
        "rows_kept": kept,
        "units_kept": units_kept,
        "kept_rows_with_missing_customer_id": kept_missing_customer,
        "missing_customer_id_treatment": "kept (units were sold; customer identity is not used by the forecast)",
        "top_removed_non_product_codes": removed_codes.most_common(15),
        "first_timestamp": min_ts,
        "last_timestamp": max_ts,
        "calendar_days": len(all_days),
        "days_without_any_kept_row": len(missing),
        "days_without_rows_by_weekday": dict(Counter(d.strftime("%A") for d in missing)),
        "non_saturday_days_without_rows": [d.isoformat() for d in missing if d.weekday() != 5],
        "rows_on_last_day": days_with_rows[last],
        "median_rows_per_trading_day": int(pd.Series(list(days_with_rows.values())).median()),
    }


def build_daily(
    clean_csv: Path,
    out_csv: Path,
    top_n: int,
    selection_end: str,
    drop_last_day: bool,
    min_selling_days: int,
) -> dict:
    """Aggregate to daily units for the top-N items and fill missing days with zeros.

    Items are ranked by number of distinct selling days on or before
    ``selection_end`` so that the frozen test period never influences which
    series are kept. A day is flagged ``closed`` when the whole business
    recorded no kept transaction on it (Saturdays and holiday shutdowns).
    """
    df = pd.read_csv(
        clean_csv,
        usecols=["date", "stock_code", "location", "units"],
        dtype={"stock_code": "category", "location": "category", "units": "float32"},
        parse_dates=["date"],
    )
    desc = {}
    with clean_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            desc.setdefault(r["stock_code"], Counter())[r["description"]] += 1
    last_day = df["date"].max()
    if drop_last_day:
        df = df[df["date"] < last_day]
    first_day, end_day = df["date"].min(), df["date"].max()
    trading_days = set(df["date"].unique())
    sel = df[df["date"] <= pd.Timestamp(selection_end)]
    rank = sel.groupby("stock_code", observed=True)["date"].nunique().sort_values(ascending=False)
    first_sale = df.groupby("stock_code", observed=True)["date"].min()
    # keep items already on sale for the whole period so every series has full history
    eligible = [c for c in rank.index if first_sale[c] <= first_day + pd.Timedelta(days=14)]
    items = eligible[:top_n]
    daily = (
        df[df["stock_code"].isin(items)]
        .groupby(["date", "location", "stock_code"], observed=True)["units"]
        .sum()
        .reset_index()
    )
    sel_days = (
        daily[daily["date"] <= pd.Timestamp(selection_end)].groupby(["location", "stock_code"], observed=True)["date"].nunique()
    )
    keep_pairs = [k for k, v in sel_days.items() if v >= min_selling_days]
    calendar = pd.date_range(first_day, end_day, freq="D")
    idx = pd.MultiIndex.from_product([calendar, range(len(keep_pairs))], names=["date", "pair"])
    pair_df = pd.DataFrame(keep_pairs, columns=["location", "stock_code"]).assign(pair=range(len(keep_pairs)))
    daily = daily.merge(pair_df, on=["location", "stock_code"], how="inner")
    full = daily.set_index(["date", "pair"])["units"].reindex(idx, fill_value=0.0).reset_index()
    full = full.merge(pair_df, on="pair").drop(columns="pair")
    full["closed"] = (~full["date"].isin(trading_days)).astype(int)
    full["promo"] = 0
    full["units"] = full["units"].round().astype(int)
    full = full.rename(columns={"stock_code": "item"})[["date", "location", "item", "units", "promo", "closed"]]
    full = full.sort_values(["location", "item", "date"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_csv, index=False, date_format="%Y-%m-%d")
    names = {c: desc[c].most_common(1)[0][0] for c in items}
    (out_csv.parent / "real_item_names.json").write_text(json.dumps(names, indent=1, sort_keys=True))
    closed_days = sorted(set(calendar) - trading_days)
    return {
        "top_n_requested": top_n,
        "selection_rule": f"distinct selling days on or before {selection_end}, on sale within 14 days of the first date",
        "items_kept": len(items),
        "series_kept": len(keep_pairs),
        "series_dropped_below_min_selling_days": int(len(sel_days) - len(keep_pairs)),
        "min_selling_days": min_selling_days,
        "first_date": str(first_day.date()),
        "last_date": str(end_day.date()),
        "dropped_partial_last_day": str(last_day.date()) if drop_last_day else None,
        "calendar_days": len(calendar),
        "closed_days": len(closed_days),
        "closed_non_saturdays": [str(d.date()) for d in closed_days if d.weekday() != 5],
        "rows_written": int(len(full)),
        "zero_rows_filled": int((full["units"] == 0).sum()),
        "share_zero_rows_on_open_days": float((full.loc[full["closed"] == 0, "units"] == 0).mean()),
    }
