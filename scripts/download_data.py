"""Download the UCI dataset and build the cleaned hourly file.

Usage:  python scripts/download_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as C  # noqa: E402
from household_power import data as D  # noqa: E402

if __name__ == "__main__":
    D.download_data()
    hourly = D.load_hourly(rebuild=True)
    print(f"Saved {len(hourly)} hourly rows to {C.HOURLY_PATH}")
