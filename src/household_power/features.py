"""Feature engineering for the feature-based (direct multi-horizon) model.

Why direct multi-horizon?
-------------------------
A model trained on ``lag_1`` and then evaluated on the test set with the
*observed* ``lag_1`` is really making 1-hour-ahead forecasts, not 24-hour
forecasts: at 23:00 it would be using the value at 22:00, which is not known
at the midnight forecast origin. To make a genuine 24-hour forecast we build
one training row per (origin, step h) pair, h = 1..24, and every feature is
computed only from data observed *before the origin* (or from the calendar,
which is known in advance).

For a target hour t forecast h steps ahead, the last observed hour is t - h.
So "the latest value" is ``y.shift(h)`` evaluated at t, a rolling mean at the
origin is ``rolling(...).mean().shift(h)``, and the same hour yesterday is
``y.shift(24)`` (always known because h <= 24).

Feature groups (used for the ablation study)
--------------------------------------------
calendar     hour, day of week, month, weekend, cyclic encodings, step h
lags         target at t-24, t-48, t-168, t-336, latest value, mean of last 3 h,
             mean of the same hour over the last 7 days and the last 4 weeks
rolling      rolling mean / std / max of the target over 6, 24, 168 h at the origin
measured     Global_reactive_power, Voltage, Global_intensity: latest value,
             24 h mean at the origin and value at t-24 (all known at the origin)
submeter     sub-metering 1-3 at t-24 and their 24 h means at the origin
conditional  realised measured variables at time t - NOT known at the origin;
             used only to demonstrate a conditional (oracle) forecast
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

GROUPS = ["calendar", "lags", "rolling", "measured", "submeter", "conditional"]


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Deterministic calendar features: known for any future timestamp."""
    f = pd.DataFrame(index=index)
    f["hour"] = index.hour
    f["dayofweek"] = index.dayofweek
    f["month"] = index.month
    f["is_weekend"] = (index.dayofweek >= 5).astype(int)
    f["hour_sin"] = np.sin(2 * np.pi * index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * index.hour / 24)
    f["dow_sin"] = np.sin(2 * np.pi * index.dayofweek / 7)
    f["dow_cos"] = np.cos(2 * np.pi * index.dayofweek / 7)
    f["doy_sin"] = np.sin(2 * np.pi * index.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * index.dayofyear / 365.25)
    return f


def _features_for_step(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """All features for target hours t when the forecast is made h steps ahead."""
    y = df[C.TARGET]
    out = calendar_features(df.index).add_prefix("cal_")
    out["cal_step"] = h

    # --- lags: only values at or before t - h are allowed --------------------
    out["lag_last"] = y.shift(h)                       # latest observation at origin
    out["lag_last3_mean"] = y.shift(h).rolling(3).mean()
    for lag in (24, 48, 168, 336):
        out[f"lag_{lag}"] = y.shift(lag)              # lag >= 24 >= h, always known
    out["lag_samehour_7d_mean"] = sum(y.shift(24 * k) for k in range(1, 8)) / 7
    out["lag_samehour_4w_mean"] = sum(y.shift(168 * k) for k in range(1, 5)) / 4

    # --- rolling windows ending at the origin -------------------------------
    for w in (6, 24, 168):
        r = y.rolling(w)
        out[f"roll_mean_{w}"] = r.mean().shift(h)
        out[f"roll_std_{w}"] = r.std().shift(h)
        out[f"roll_max_{w}"] = r.max().shift(h)

    # --- other measured variables, known at the origin ----------------------
    for v in C.MEASURED_VARS:
        out[f"meas_{v}_last"] = df[v].shift(h)
        out[f"meas_{v}_mean24"] = df[v].rolling(24).mean().shift(h)
        out[f"meas_{v}_lag24"] = df[v].shift(24)
    for v in C.SUBMETER_VARS:
        out[f"sub_{v}_lag24"] = df[v].shift(24)
        out[f"sub_{v}_mean24"] = df[v].rolling(24).mean().shift(h)

    # --- realised future values (conditional forecast only) -----------------
    for v in C.MEASURED_VARS:
        out[f"cond_{v}_t"] = df[v]

    out["target"] = y
    out["step"] = h
    return out


def build_supervised(df: pd.DataFrame, horizon: int = C.HORIZON) -> pd.DataFrame:
    """Long supervised table with one row per (target hour, step) pair.

    The index is the target timestamp t; the forecast origin is
    t - (step - 1) hours (the first hour that is forecast).
    """
    frames = [_features_for_step(df, h) for h in range(1, horizon + 1)]
    table = pd.concat(frames)
    table["origin"] = table.index - pd.to_timedelta(table["step"] - 1, unit="h")
    return table.dropna()


def columns_for(groups) -> callable:
    """Return a selector giving the feature columns for a list of groups."""
    prefixes = {
        "calendar": ("cal_",),
        "lags": ("lag_",),
        "rolling": ("roll_",),
        "measured": ("meas_",),
        "submeter": ("sub_",),
        "conditional": ("cond_",),
    }
    wanted = tuple(p for g in groups for p in prefixes[g])

    def select(table: pd.DataFrame) -> list[str]:
        return [c for c in table.columns if c.startswith(wanted)]

    return select


def feature_group(column: str) -> str:
    for g, p in [("calendar", "cal_"), ("lags", "lag_"), ("rolling", "roll_"),
                 ("measured", "meas_"), ("submeter", "sub_"), ("conditional", "cond_")]:
        if column.startswith(p):
            return g
    return "other"
