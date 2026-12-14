# Verification

What has been checked by actually running it, and what has not.

## Verified by execution (Linux, Python 3.12)

- **Clean install:** a fresh clone with a fresh virtual environment installed from the pinned requirement files with no workaround; `pip check` was clean.
- **Tests:** `make test` passes with 98 tests, also from that fresh clone.
- **Synthetic results reproduce:** retraining the synthetic pipeline in a fresh clone gave the same values as the committed `artifacts/synthetic/metrics.json` (everything except runtime).
- **Real-data results reproduce:** re-running the UCI Online Retail II pipeline from the same code gave the same values as the committed `artifacts/real/metrics.json` (everything except runtime), and identical test-period predictions and calibration files.
- **API:** `make check-api` called every endpoint of a running server, including the 404 and 422 cases (`docs/api_check.json`).
- **Dashboard:** a Playwright script clicked through every control on the running app and took the screenshots in `docs/screenshots/` (`docs/screenshots/ui_check.json`).
- **No leakage:** tests check that features and calibration use past data only.
- **GitHub Actions:** the test workflow passed on GitHub (Ubuntu, Python 3.12) on the first push; it runs on every push and pull request.

## Not verified

- **Docker:** `Dockerfile` and `docker-compose.yml` have never been built or run.
- **macOS:** the quickstart was run on Linux only.
- **Other platforms:** results were not compared across operating systems or thread counts.
