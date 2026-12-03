"""Data acquisition and preparation.

Steps
-----
1. Download and unzip the UCI file (with a mirror as fallback).
2. Parse ``Date`` + ``Time`` into a single timestamp index.
3. Convert the ``?`` placeholders to NaN and audit missingness.
4. Resample one-minute readings to hourly means, discarding hours with too
   few valid minutes.
5. Fill short gaps by linear interpolation and long gaps with the value from
   the same hour one week earlier (seasonal imputation), flagging every
   imputed hour so it can be excluded or discussed later.
"""

from __future__ import annotations

import urllib.request
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_data(force: bool = False) -> None:
    """Download and extract the raw dataset if it is not already on disk."""
    C.ensure_dirs()
    if C.TXT_PATH.exists() and not force:
        return

    if not C.ZIP_PATH.exists() or force:
        last_error = None
        for url in C.DATA_URLS:
            try:
                print(f"Downloading {url}")
                urllib.request.urlretrieve(url, C.ZIP_PATH)
                break
            except Exception as err:  # noqa: BLE001 - try the next mirror
                print(f"  failed: {err}")
                last_error = err
        else:
            raise RuntimeError(f"Could not download the dataset: {last_error}")

    with ZipFile(C.ZIP_PATH) as zf:
        # The UCI 'static' zip and the mirror both contain the same .txt
        member = [m for m in zf.namelist() if m.endswith(".txt")][0]
        zf.extract(member, C.RAW_DIR)
        extracted = C.RAW_DIR / member
        if extracted != C.TXT_PATH:
            extracted.rename(C.TXT_PATH)


# ---------------------------------------------------------------------------
# Load minute-level data
# ---------------------------------------------------------------------------
def load_minute_data() -> pd.DataFrame:
    """Return the raw one-minute data with a DatetimeIndex.

    Missing measurements are coded as '?' in the source file and become NaN.
    """
    download_data()
    df = pd.read_csv(C.TXT_PATH, sep=";", na_values="?", low_memory=False)
    df.index = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S")
    df.index.name = "datetime"
    df = df.drop(columns=["Date", "Time"]).astype("float64").sort_index()
    return df


def missingness_report(minute: pd.DataFrame) -> pd.DataFrame:
    """Summarise missing minutes and the length of gaps in the target."""
    is_na = minute[C.TARGET].isna()
    # Label consecutive runs of missing values and measure their lengths
    run_id = (is_na != is_na.shift()).cumsum()
    gap_lengths = is_na.groupby(run_id).sum()
    gap_lengths = gap_lengths[gap_lengths > 0]

    full_index = pd.date_range(minute.index.min(), minute.index.max(), freq="min")
    report = pd.DataFrame(
        {
            "n_minutes": [len(minute)],
            "n_expected_minutes": [len(full_index)],
            "n_missing_target": [int(is_na.sum())],
            "pct_missing_target": [100 * is_na.mean()],
            "n_gaps": [len(gap_lengths)],
            "longest_gap_minutes": [int(gap_lengths.max()) if len(gap_lengths) else 0],
            "n_gaps_over_1h": [int((gap_lengths > 60).sum())],
            "n_gaps_over_1day": [int((gap_lengths > 1440).sum())],
            "start": [minute.index.min()],
            "end": [minute.index.max()],
        }
    )
    return report


# ---------------------------------------------------------------------------
# Hourly resampling and gap filling
# ---------------------------------------------------------------------------
def resample_hourly(minute: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to hourly means, keeping only well-observed hours.

    An hour needs at least ``MIN_MINUTES_PER_HOUR`` valid minutes, otherwise
    its mean would be dominated by a handful of readings.
    """
    counts = minute[C.TARGET].resample(C.FREQ).count()
    hourly = minute.resample(C.FREQ).mean()
    hourly.loc[counts < C.MIN_MINUTES_PER_HOUR, :] = np.nan
    hourly["n_valid_minutes"] = counts
    return hourly


def fill_gaps(hourly: pd.DataFrame) -> pd.DataFrame:
    """Fill missing hours and add an ``imputed`` flag.

    * Gaps up to ``MAX_INTERP_HOURS`` long: time interpolation.
    * Longer gaps (some last several days): copy the same hour one week
      earlier, which keeps the daily and weekly shape instead of drawing a
      straight line across days. Repeated if the previous week is also missing.
    """
    out = hourly.copy()
    value_cols = [c for c in out.columns if c != "n_valid_minutes"]
    missing = out[C.TARGET].isna()
    out["imputed"] = missing.astype(int)

    # 1) short gaps
    out[value_cols] = out[value_cols].interpolate(method="time", limit=C.MAX_INTERP_HOURS, limit_area="inside")
    # Undo partial interpolation inside long gaps so the long gap is filled consistently
    run_id = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run_id).transform("sum")
    long_gap = missing & (run_len > C.MAX_INTERP_HOURS)
    out.loc[long_gap, value_cols] = np.nan

    # 2) long gaps: same hour last week (iterate in case last week is also missing)
    for _ in range(10):
        still = out[C.TARGET].isna()
        if not still.any():
            break
        shifted = out[value_cols].shift(C.WEEKLY_PERIOD)
        out.loc[still, value_cols] = shifted.loc[still]

    # Leading rows with no history (first hours of the file) are dropped
    out = out.dropna(subset=[C.TARGET])
    return out


def load_hourly(rebuild: bool = False) -> pd.DataFrame:
    """Return the cleaned hourly dataset, building and caching it if needed.

    The first partial hour (17:24-17:59 on 16/12/2006) and the final partial
    day are kept here; the modelling code slices by date.
    """
    C.ensure_dirs()
    if C.HOURLY_PATH.exists() and not rebuild:
        return pd.read_csv(C.HOURLY_PATH, index_col=0, parse_dates=True).asfreq(C.FREQ)

    minute = load_minute_data()
    hourly = fill_gaps(resample_hourly(minute))
    # Start on the first full day so daily/weekly cycles align with midnight
    hourly = hourly.loc["2006-12-17":].asfreq(C.FREQ)
    hourly.to_csv(C.HOURLY_PATH)
    missingness_report(minute).to_csv(C.METRICS_DIR / "missingness_report.csv", index=False)
    return hourly


def train_test_split(series: pd.Series | pd.DataFrame, test_end: str = C.TEST_END, test_days: int = C.TEST_DAYS):
    """Split at the start of the test period (last ``test_days`` full days).

    Returns
    -------
    train, test : same type as ``series``
        ``train`` ends at the first forecast origin. ``test`` covers the
        ``test_days * 24`` hours that are forecast in 24-hour blocks.
    """
    end = pd.Timestamp(test_end)
    test_start = end - pd.Timedelta(hours=test_days * 24 - 1)
    data = series.loc[:end]
    train = data.loc[: test_start - pd.Timedelta(hours=1)]
    test = data.loc[test_start:]
    return train, test


def forecast_origins(test_index: pd.DatetimeIndex, horizon: int = C.HORIZON) -> list[pd.Timestamp]:
    """Forecast origins = first timestamp of every 24-hour block in the test set."""
    return list(test_index[::horizon])
