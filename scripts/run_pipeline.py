"""Run the full household power forecasting pipeline.

Usage
-----
    python scripts/run_pipeline.py              # everything (uses cached SARIMA grid if present)
    python scripts/run_pipeline.py --skip-eda   # skip the EDA figures
    python scripts/run_pipeline.py --force-grid # re-run the 147-model SARIMA grid search (slow)

Outputs are written to outputs/forecasts, outputs/metrics and outputs/figures.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power.pipeline import run_pipeline  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-eda", action="store_true", help="skip exploratory figures")
    parser.add_argument("--force-grid", action="store_true", help="re-run the SARIMA grid search")
    args = parser.parse_args()
    run_pipeline(skip_eda=args.skip_eda, force_grid=args.force_grid)
