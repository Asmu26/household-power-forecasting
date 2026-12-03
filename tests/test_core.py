"""Unit tests for the key building blocks (run with ``pytest``).

The tests use small synthetic series so they run in seconds and do not need
the real dataset.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as C  # noqa: E402
from household_power import data as D  # noqa: E402
from household_power import evaluation as E  # noqa: E402
from household_power import features as F  # noqa: E402
from household_power.models import benchmarks as B  # noqa: E402


@pytest.fixture
def hourly():
    """Five weeks of synthetic hourly data with a daily cycle."""
    idx = pd.date_range("2010-01-01", periods=24 * 35, freq="h")
    rng = np.random.default_rng(0)
    y = 1 + np.sin(2 * np.pi * idx.hour / 24) + 0.1 * rng.standard_normal(len(idx))
    df = pd.DataFrame({C.TARGET: y}, index=idx)
    for v in C.MEASURED_VARS + C.SUBMETER_VARS:
        df[v] = rng.random(len(idx))
    return df


# --- evaluation -------------------------------------------------------------
def test_perfect_forecast_has_zero_errors():
    y = pd.Series(np.arange(48, dtype=float))
    assert E.mae(y, y) == 0
    assert E.rmse(y, y) == 0
    assert E.mase(y, y, y_train=pd.Series(np.random.rand(100))) == 0


def test_mase_equals_one_for_in_sample_seasonal_naive():
    y = pd.Series(np.random.default_rng(1).random(24 * 10))
    f = y.shift(24).iloc[24:]
    assert E.mase(y.iloc[24:], f, y, period=24) == pytest.approx(1.0)


def test_bias_sign():
    assert E.bias([1, 1], [2, 2]) == 1.0  # over-forecast -> positive


# --- benchmarks -------------------------------------------------------------
def test_benchmark_lengths_and_values(hourly):
    y = hourly[C.TARGET]
    origins = [y.index[-48], y.index[-24]]
    out = B.rolling_benchmarks(y, origins)
    assert len(out) == 48
    # daily seasonal naive at the first origin equals the previous day
    expected = y.loc[origins[0] - pd.Timedelta(hours=24): origins[0] - pd.Timedelta(hours=1)].to_numpy()
    np.testing.assert_allclose(out["seasonal_naive_daily"].iloc[:24].to_numpy(), expected)


def test_drift_is_linear():
    h = pd.Series([0.0, 1.0, 2.0, 3.0])
    np.testing.assert_allclose(B.drift_forecast(h, 3), [4.0, 5.0, 6.0])


# --- features: no look-ahead ---------------------------------------------------
def test_features_do_not_use_future_target(hourly):
    """Changing the target at and after an origin must not change any
    non-conditional feature of rows forecast from that origin."""
    table = F.build_supervised(hourly)
    origin = hourly.index[-48]
    cols = [c for c in table.columns if c.startswith(("cal_", "lag_", "roll_", "meas_", "sub_"))]
    before = table[table.origin == origin][cols]

    altered = hourly.copy()
    altered.loc[origin:, C.TARGET] = 999.0
    altered.loc[origin:, C.MEASURED_VARS + C.SUBMETER_VARS] = 999.0
    after = F.build_supervised(altered)
    after = after[after.origin == origin][cols]
    pd.testing.assert_frame_equal(before, after)


def test_supervised_table_has_all_steps(hourly):
    table = F.build_supervised(hourly)
    assert set(table["step"].unique()) == set(range(1, C.HORIZON + 1))


# --- data -------------------------------------------------------------------
def test_fill_gaps_leaves_no_missing_target(hourly):
    df = hourly.copy()
    df["n_valid_minutes"] = 60
    df.iloc[200:202, 0] = np.nan          # short gap
    df.iloc[400:460, 0] = np.nan          # long gap (60 h)
    filled = D.fill_gaps(df)
    assert filled[C.TARGET].isna().sum() == 0
    assert filled["imputed"].sum() == 62


def test_split_sizes(hourly):
    train, test = D.train_test_split(hourly[C.TARGET], test_end=str(hourly.index[-1]), test_days=7)
    assert len(test) == 7 * 24
    assert train.index[-1] < test.index[0]
    assert len(D.forecast_origins(test.index)) == 7
