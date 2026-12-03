"""Central configuration for the household power forecasting project.

Every path, constant and experimental design choice lives here so that
notebooks, scripts and tests all use exactly the same settings.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODEL_DIR = OUTPUT_DIR / "model_objects"

ALL_DIRS = [RAW_DIR, INTERIM_DIR, PROCESSED_DIR, FIGURE_DIR, FORECAST_DIR, METRICS_DIR, MODEL_DIR]

# ---------------------------------------------------------------------------
# Data source
# ---------------------------------------------------------------------------
# Primary source is the UCI repository. The mirror is an unmodified copy of
# the same zip (identical file, dated 2012-10-12) used only if UCI is down.
DATA_URLS = [
    "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip",
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/household_power_consumption.zip",
]
ZIP_PATH = RAW_DIR / "household_power_consumption.zip"
TXT_PATH = RAW_DIR / "household_power_consumption.txt"
HOURLY_PATH = PROCESSED_DIR / "household_power_hourly.csv"

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------
TARGET = "Global_active_power"          # kW, hourly mean
MEASURED_VARS = ["Global_reactive_power", "Voltage", "Global_intensity"]
SUBMETER_VARS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]

# ---------------------------------------------------------------------------
# Forecasting design
# ---------------------------------------------------------------------------
FREQ = "h"
HORIZON = 24                 # forecast the next 24 hours
DAILY_PERIOD = 24
WEEKLY_PERIOD = 168
TEST_DAYS = 14               # last 14 complete days form the test period
# The final day in the file (26/11/2010) stops at 21:02, so the last complete
# day is 25/11/2010. The test period is the 14 days ending there. Each day is
# one forecast origin (midnight) -> 14 rolling origins x 24 h = 336 test hours.
TEST_END = "2010-11-25 23:00"

# SARIMA settings
SARIMA_TRAIN_WEEKS = 8       # estimation window for SARIMA (8 weeks = 1344 h)
SARIMA_P_RANGE = range(0, 7)  # p = 0..6
SARIMA_D_RANGE = range(0, 3)  # d = 0..2
SARIMA_Q_RANGE = range(0, 7)  # q = 0..6

# Gap handling during resampling
MIN_MINUTES_PER_HOUR = 30    # hours with fewer valid minutes are set missing
MAX_INTERP_HOURS = 3         # short gaps are linearly interpolated

RANDOM_STATE = 42
QUANTILES = [0.1, 0.5, 0.9]


def ensure_dirs() -> None:
    """Create every output/data directory if it does not already exist."""
    for path in ALL_DIRS:
        path.mkdir(parents=True, exist_ok=True)
