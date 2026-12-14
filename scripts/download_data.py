"""Download the UCI Online Retail II archive and record provenance.

Usage: python scripts/download_data.py

Writes the zip and the extracted xlsx to data/raw/ (git-ignored) and writes
data/PROVENANCE.md with URL, SHA256, size and download date. Nothing here is
executed from the archive; it is only unzipped.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import re
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
PAGE = "https://archive.ics.uci.edu/dataset/502/online+retail+ii"
CITATION = (
    "Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5CG6D."
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 2) -> None:
    last = None
    for attempt in range(1, tries + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            return
        except Exception as exc:  # network errors are reported, then retried once
            last = exc
            print(f"attempt {attempt} failed: {exc}", file=sys.stderr)
    raise SystemExit(f"download failed after {tries} attempts: {last}")


def license_seen_on_page() -> str:
    """Look for the licence string on the dataset page (best effort)."""
    try:
        html = requests.get(PAGE, timeout=60).text
    except Exception as exc:
        return f"page fetch failed ({exc})"
    m = re.search(r"Creative Commons Attribution 4\.0 International[^<\"]{0,20}", html)
    return f'found on page: "{m.group(0).strip()}"' if m else "licence string not found in page HTML"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / "online_retail_ii.zip"
    if not zpath.exists():
        download(URL, zpath)
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        z.extractall(RAW)
    lines = [
        "# Data provenance",
        "",
        "## UCI Online Retail II (real benchmark)",
        "",
        f"- Dataset page: {PAGE}",
        f"- Download URL: {URL}",
        f"- Downloaded (UTC): {dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M')}",
        f"- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0); check at download time: {license_seen_on_page()}",
        f"- Citation: {CITATION}",
        "",
        "| File | Size (bytes) | SHA256 |",
        "| --- | ---: | --- |",
        f"| {zpath.name} | {zpath.stat().st_size} | `{sha256(zpath)}` |",
    ]
    for n in names:
        p = RAW / n
        if p.is_file():
            lines.append(f"| {n} | {p.stat().st_size} | `{sha256(p)}` |")
    lines += [
        "",
        "Raw files stay in `data/raw/` and are not committed. The repository only",
        "contains the derived daily aggregate `data/processed/real_daily.csv`",
        "(built by `scripts/prepare_real_data.py`), which is an adaptation of the",
        "dataset above and is shared under the same CC BY 4.0 terms with this attribution.",
        "",
        "## Synthetic data",
        "",
        "`data/processed/synthetic_daily.csv` is produced by",
        "`python -m demand_planner.synth` from a fixed seed; it contains no real data.",
        "",
    ]
    (ROOT / "data" / "PROVENANCE.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
