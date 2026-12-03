"""Benchmark forecasts (Hyndman & Athanasopoulos, 2021, ch. 5).

Each function takes the history available at a forecast origin and returns
the next ``horizon`` values. ``rolling_benchmarks`` applies them at every
origin of the test period so they are evaluated exactly like the other models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C


def mean_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Average of all history: assumes no structure at all."""
    return np.full(horizon, history.mean())


def naive_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Last observed value carried forward (random-walk forecast)."""
    return np.full(horizon, history.iloc[-1])


def seasonal_naive_forecast(history: pd.Series, horizon: int, period: int) -> np.ndarray:
    """Value from the same hour one season ago (period 24 = yesterday,
    168 = same hour last week). For horizon <= period no recursion is needed."""
    last_season = history.iloc[-period:].to_numpy()
    reps = int(np.ceil(horizon / period))
    return np.tile(last_season, reps)[:horizon]


def drift_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Naive plus the average change over the whole history (a straight line
    through the first and last observations, extrapolated)."""
    slope = (history.iloc[-1] - history.iloc[0]) / (len(history) - 1)
    return history.iloc[-1] + slope * np.arange(1, horizon + 1)


BENCHMARKS = {
    "mean": mean_forecast,
    "naive": naive_forecast,
    "seasonal_naive_daily": lambda h, n: seasonal_naive_forecast(h, n, C.DAILY_PERIOD),
    "seasonal_naive_weekly": lambda h, n: seasonal_naive_forecast(h, n, C.WEEKLY_PERIOD),
    "drift": drift_forecast,
}


def rolling_benchmarks(y: pd.Series, origins, horizon: int = C.HORIZON) -> pd.DataFrame:
    """Wide DataFrame (index = forecast timestamps) with one column per benchmark."""
    blocks = []
    for origin in origins:
        hist = y.loc[: origin - pd.Timedelta(hours=1)]
        idx = pd.date_range(origin, periods=horizon, freq=C.FREQ)
        blocks.append(pd.DataFrame({name: f(hist, horizon) for name, f in BENCHMARKS.items()}, index=idx))
    return pd.concat(blocks)


def benchmark_intervals(y_train: pd.Series, forecast: pd.Series, period: int, z: float = 1.2816) -> pd.DataFrame:
    """80% interval for a seasonal naive forecast from its in-sample residual SD
    (Hyndman & Athanasopoulos 2021, sec. 5.5). For h <= period the SD does not grow."""
    resid = (y_train - y_train.shift(period)).dropna()
    sd = resid.std()
    return pd.DataFrame({"lo80": (forecast - z * sd).clip(lower=0), "hi80": forecast + z * sd})
