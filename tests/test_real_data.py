"""Cleaning and aggregation rules, exercised on a tiny hand-made transaction file (no network)."""
import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from demand_planner import real_data

ROOT = Path(__file__).resolve().parents[1]
HEADER = ["sheet"] + real_data.RAW_COLUMNS


def write_raw(path, rows):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)


@pytest.fixture()
def raw(tmp_path):
    rows = [
        ["a", "1001", "10001", "MUG", 5, "2011-01-03 10:00:00", 2.5, "17850", "United Kingdom"],
        ["a", "1001", "10001", "MUG", 5, "2011-01-03 10:00:00", 2.5, "17850", "United Kingdom"],  # exact duplicate
        ["b", "1001", "10001", "MUG", 5, "2011-01-03 10:00:00", 2.5, "17850", "United Kingdom"],  # duplicate from other sheet
        ["a", "C1002", "10001", "MUG", -2, "2011-01-04 10:00:00", 2.5, "17850", "United Kingdom"],  # cancellation
        ["a", "1003", "10001", "MUG", -9, "2011-01-04 11:00:00", 0, "", "United Kingdom"],  # stock adjustment
        ["a", "1004", "POST", "POSTAGE", 1, "2011-01-04 12:00:00", 18, "12345", "France"],  # non-product
        ["a", "1005", "10001", "MUG", 3, "2011-01-04 13:00:00", 0, "", "United Kingdom"],  # zero price
        ["a", "1006", "10001", "MUG", 4, "2011-01-05 09:00:00", 2.5, "", "United Kingdom"],  # missing customer: kept
        ["a", "1007", "10002b", "BOWL", 6, "2011-01-05 09:30:00", 1.0, "12345", "France"],  # lower-case suffix
        ["a", "1008", "10001", "MUG", 7, "bad-date", 2.5, "17850", "United Kingdom"],
        ["a", "1009", "10001", "MUG", 2, "2011-01-07 09:00:00", 2.5, "17850", "United Kingdom"],
    ]
    path = tmp_path / "raw.csv"
    write_raw(path, rows)
    return path


def test_cleaning_audit_counts_each_rule(raw, tmp_path):
    audit = real_data.clean_rows(raw, tmp_path / "clean.csv")
    removed = {s["step"]: s["rows_removed"] for s in audit["steps"]}
    assert audit["raw_rows"] == 11
    assert removed == {
        "missing_or_bad_date": 1, "exact_duplicate_row": 2, "cancellation_invoice_C": 1,
        "non_positive_quantity": 1, "non_product_stock_code": 1, "non_positive_price": 1,
    }
    assert audit["rows_kept"] == 4 and audit["units_kept"] == 5 + 4 + 6 + 2
    assert audit["kept_rows_with_missing_customer_id"] == 1


def test_audit_steps_chain_without_gaps(raw, tmp_path):
    audit = real_data.clean_rows(raw, tmp_path / "clean.csv")
    steps = audit["steps"]
    assert steps[0]["rows_before"] == audit["raw_rows"]
    for a, b in zip(steps, steps[1:]):
        assert a["rows_after"] == b["rows_before"] == a["rows_before"] - a["rows_removed"]
    assert steps[-1]["rows_after"] == audit["rows_kept"]


def test_clean_rows_normalise_code_and_location(raw, tmp_path):
    real_data.clean_rows(raw, tmp_path / "clean.csv")
    clean = pd.read_csv(tmp_path / "clean.csv", dtype=str)
    assert set(clean["stock_code"]) == {"10001", "10002B"}
    assert set(clean["location"]) == {"UK", "REST"}


def test_calendar_gaps_are_reported(raw, tmp_path):
    audit = real_data.clean_rows(raw, tmp_path / "clean.csv")
    assert audit["calendar_days"] == 5 and audit["days_without_any_kept_row"] == 2  # 4 Jan (all removed), 6 Jan


def test_build_daily_fills_zeros_and_flags_closed_days(raw, tmp_path):
    real_data.clean_rows(raw, tmp_path / "clean.csv")
    info = real_data.build_daily(tmp_path / "clean.csv", tmp_path / "out" / "real_daily.csv", top_n=5,
                                 selection_end="2011-01-07", drop_last_day=False, min_selling_days=1)
    daily = pd.read_csv(tmp_path / "out" / "real_daily.csv", parse_dates=["date"], dtype={"item": str})
    mug = daily[(daily["item"] == "10001") & (daily["location"] == "UK")].set_index("date")
    assert list(mug["units"]) == [5, 0, 4, 0, 2]
    assert list(mug["closed"]) == [0, 1, 0, 1, 0]
    assert info["closed_days"] == 2 and info["calendar_days"] == 5
    assert not daily.duplicated(["date", "location", "item"]).any()


def test_item_selection_ignores_dates_after_selection_end(raw, tmp_path):
    real_data.clean_rows(raw, tmp_path / "clean.csv")
    info = real_data.build_daily(tmp_path / "clean.csv", tmp_path / "out" / "real_daily.csv", top_n=5,
                                 selection_end="2011-01-04", drop_last_day=True, min_selling_days=1)
    daily = pd.read_csv(tmp_path / "out" / "real_daily.csv", dtype={"item": str})
    assert set(daily["item"]) == {"10001"}  # 10002B first sells after the selection date
    assert info["dropped_partial_last_day"] == "2011-01-07" and daily["date"].max() == "2011-01-05"


@pytest.mark.parametrize("code,ok", [("85123A", True), ("22423", True), ("POST", False), ("DOT", False), ("M", False),
                                      ("BANK CHARGES", False), ("GIFT_0001_20", False), ("C2", False), ("1234", False)])
def test_product_code_pattern(code, ok):
    assert bool(real_data.PRODUCT_CODE.match(code)) is ok


def test_committed_daily_file_is_complete_and_attributed():
    path = ROOT / "data" / "processed" / "real_daily.csv"
    if not path.exists():
        pytest.skip("real aggregate not built")
    daily = pd.read_csv(path, parse_dates=["date"], dtype={"item": str})
    n_days = (daily["date"].max() - daily["date"].min()).days + 1
    assert (daily.groupby(["location", "item"])["date"].nunique() == n_days).all()
    assert (daily["units"] >= 0).all() and (daily.loc[daily["closed"] == 1, "units"] == 0).all()
    audit = json.loads((ROOT / "data" / "processed" / "real_cleaning_audit.json").read_text())
    assert audit["cleaning"]["steps"][-1]["rows_after"] == audit["cleaning"]["rows_kept"]
    assert "10.24432/C5CG6D" in (ROOT / "data" / "PROVENANCE.md").read_text()
