"""Convert, clean and aggregate the UCI Online Retail II download.

Usage: python scripts/prepare_real_data.py [--skip-convert]
Outputs: data/processed/real_daily.csv, data/processed/real_item_names.json,
         data/processed/real_cleaning_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from demand_planner import real_data  # noqa: E402

RAW_XLSX = ROOT / "data" / "raw" / "online_retail_II.xlsx"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-convert", action="store_true", help="reuse data/interim/raw_rows.csv")
    ap.add_argument("--top-n", type=int, default=50)
    ap.add_argument("--selection-end", default="2011-09-15", help="last date used to choose items (before the test period)")
    ap.add_argument("--min-selling-days", type=int, default=60)
    args = ap.parse_args()
    INTERIM.mkdir(parents=True, exist_ok=True)
    raw_csv, clean_csv = INTERIM / "raw_rows.csv", INTERIM / "clean_rows.csv"
    audit: dict = {}
    if not (args.skip_convert and raw_csv.exists()):
        if not RAW_XLSX.exists():
            raise SystemExit("run scripts/download_data.py first")
        audit["rows_per_sheet"] = real_data.xlsx_to_csv(RAW_XLSX, raw_csv)
        print("converted", audit["rows_per_sheet"], flush=True)
    audit["cleaning"] = real_data.clean_rows(raw_csv, clean_csv)
    print("cleaned", audit["cleaning"]["rows_kept"], flush=True)
    last_rows = audit["cleaning"]["rows_on_last_day"]
    partial = last_rows < 0.6 * audit["cleaning"]["median_rows_per_trading_day"] or audit["cleaning"]["last_timestamp"][11:13] < "15"
    audit["aggregation"] = real_data.build_daily(
        clean_csv, PROCESSED / "real_daily.csv", args.top_n, args.selection_end, bool(partial), args.min_selling_days
    )
    prev = PROCESSED / "real_cleaning_audit.json"
    if "rows_per_sheet" not in audit and prev.exists():
        audit["rows_per_sheet"] = json.loads(prev.read_text()).get("rows_per_sheet")
    prev.write_text(json.dumps(audit, indent=1, default=str))
    print(json.dumps(audit, indent=1, default=str))


if __name__ == "__main__":
    main()
