"""Exhaustive SARIMA order search (p=0..6, d=0..2, q=0..6, seasonal (0,1,1)24).

This is the slowest step of the project (roughly 35-45 minutes on 2 CPU cores),
so it is run separately and its result cached in
outputs/metrics/sarima_grid_search.csv. The main pipeline reads that file and
only re-runs the search if it is missing or ``--force`` is given.

Usage:  python scripts/sarima_grid_search.py [--n-jobs 2]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as C  # noqa: E402
from household_power import data as D  # noqa: E402
from household_power.models import sarimax as S  # noqa: E402


def main(n_jobs: int = 2) -> None:
    hourly = D.load_hourly()
    train, _ = D.train_test_split(hourly[C.TARGET])
    y = train.iloc[-C.SARIMA_TRAIN_WEEKS * C.WEEKLY_PERIOD:]
    print(f"Grid search on {len(y)} hourly points: {y.index[0]} to {y.index[-1]}")
    grid = S.grid_search(y, n_jobs=n_jobs)
    grid.to_csv(C.METRICS_DIR / "sarima_grid_search_raw.csv", index=False)
    print("Refining the best non-converged candidates...")
    grid = S.refine_top(grid, y, k=6, n_jobs=n_jobs)
    grid.to_csv(C.METRICS_DIR / "sarima_grid_search.csv", index=False)
    print(grid.head(10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-jobs", type=int, default=2)
    main(parser.parse_args().n_jobs)
