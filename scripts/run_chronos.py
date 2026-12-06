"""Run the Chronos-2 foundation model (Part 7) on its own.

The main pipeline calls this script in a separate Python process so that
PyTorch is never loaded alongside XGBoost (their OpenMP libraries can clash
and crash Python on macOS). It can also be run by hand:

    python scripts/run_chronos.py

Writes outputs/forecasts/chronos2_forecasts.csv,
outputs/metrics/chronos2_context_sensitivity.csv and
outputs/metrics/chronos2_runtime.json.
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from household_power import config as C  # noqa: E402
from household_power import data as D  # noqa: E402
from household_power.models import foundation as F  # noqa: E402

if __name__ == "__main__":
    y = D.load_hourly().loc[: C.TEST_END][C.TARGET]
    _, test = D.train_test_split(y)
    F.run_and_save(y, D.forecast_origins(test.index))
    print("Chronos-2 forecasts saved to", C.FORECAST_DIR / "chronos2_forecasts.csv")
