# Data provenance

## UCI Online Retail II (real benchmark)

- Dataset page: https://archive.ics.uci.edu/dataset/502/online+retail+ii
- Download URL: https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip
- Downloaded (UTC): 2026-12-14 03:25
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0); check at download time: found on page: "Creative Commons Attribution 4.0 International"
- Citation: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D.

| File | Size (bytes) | SHA256 |
| --- | ---: | --- |
| online_retail_ii.zip | 45622418 | `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb` |
| online_retail_II.xlsx | 45622278 | `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980` |

Raw files stay in `data/raw/` and are not committed. The repository only
contains the derived daily aggregate `data/processed/real_daily.csv`
(built by `scripts/prepare_real_data.py`), which is an adaptation of the
dataset above and is shared under the same CC BY 4.0 terms with this attribution.

## Synthetic data

`data/processed/synthetic_daily.csv` is produced by
`python -m demand_planner.synth` from a fixed seed; it contains no real data.
