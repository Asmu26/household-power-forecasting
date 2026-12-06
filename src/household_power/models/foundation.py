"""Time-series foundation model: Amazon Chronos-2 (zero-shot).

Chronos-2 (Ansari et al., 2025) is a pre-trained transformer that produces
probabilistic multi-step forecasts directly from a context window, without
fitting any parameters to this household. We use it in two ways:

* ``chronos2``           - target-only zero-shot forecast (fair comparison with
                           SARIMA and the benchmarks; a true forecast).
* ``chronos2_calendar``  - the same model given *known-future* calendar
                           covariates (hour of day, day of week, weekend flag),
                           which Chronos-2 supports natively. Still a true
                           forecast because calendar values are known ahead.

All 14 forecast origins are sent in one batched call: each origin becomes a
separate ``id`` whose context is the history up to that origin.
The model weights (~120M parameters) are downloaded from Hugging Face on first
use; everything runs on CPU in about a minute.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .. import config as C

MODEL_ID = "amazon/chronos-2"
CONTEXT_HOURS = 24 * 7 * 8  # 8 weeks of context, the same window SARIMA is fitted on


def _calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({
        "hour": index.hour.astype(float),
        "dayofweek": index.dayofweek.astype(float),
        "is_weekend": (index.dayofweek >= 5).astype(float),
    }, index=index)


def build_frames(y: pd.Series, origins, horizon: int = C.HORIZON, context: int = CONTEXT_HOURS,
                 with_calendar: bool = False):
    """Long-format context (and optional future-covariate) frames for Chronos-2."""
    ctx, fut = [], []
    for origin in origins:
        hist = y.loc[: origin - pd.Timedelta(hours=1)].iloc[-context:]
        item = origin.strftime("%Y-%m-%d")
        frame = pd.DataFrame({"id": item, "timestamp": hist.index, "target": hist.values})
        if with_calendar:
            frame = pd.concat([frame, _calendar(hist.index).reset_index(drop=True)], axis=1)
            fidx = pd.date_range(origin, periods=horizon, freq=C.FREQ)
            f = pd.concat([pd.DataFrame({"id": item, "timestamp": fidx}),
                           _calendar(fidx).reset_index(drop=True)], axis=1)
            fut.append(f)
        ctx.append(frame)
    context_df = pd.concat(ctx, ignore_index=True)
    future_df = pd.concat(fut, ignore_index=True) if with_calendar else None
    return context_df, future_df


def _quantile_col(frame: pd.DataFrame, q: float):
    for col in (q, str(q), f"{q:.1f}", f"{q:.2f}"):
        if col in frame.columns:
            return col
    raise KeyError(f"No column for quantile {q}: {list(frame.columns)}")


_PIPE = {}


def chronos2_forecast(y: pd.Series, origins, horizon: int = C.HORIZON, with_calendar: bool = False,
                      device: str | None = None, context: int = CONTEXT_HOURS) -> tuple[pd.DataFrame, float]:
    """Return (forecasts, seconds). Forecast frame has median and 80% interval."""
    import torch
    from chronos import Chronos2Pipeline

    torch.manual_seed(C.RANDOM_STATE)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device not in _PIPE:  # load the weights once per session
        _PIPE[device] = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map=device)
    pipe = _PIPE[device]
    context_df, future_df = build_frames(y, origins, horizon, context=context, with_calendar=with_calendar)

    start = time.time()
    pred = pipe.predict_df(
        context_df,
        future_df=future_df,
        prediction_length=horizon,
        quantile_levels=C.QUANTILES,
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )
    seconds = time.time() - start

    pred = pred.sort_values(["id", "timestamp"])
    out = pd.DataFrame({
        "origin": pd.to_datetime(pred["id"]).values,
        "forecast": pred[_quantile_col(pred, 0.5)].values,
        "lo80": pred[_quantile_col(pred, 0.1)].values,
        "hi80": pred[_quantile_col(pred, 0.9)].values,
    }, index=pd.DatetimeIndex(pred["timestamp"].values))
    # Power cannot be negative
    out[["forecast", "lo80", "hi80"]] = out[["forecast", "lo80", "hi80"]].clip(lower=0)
    return out, seconds


def context_sensitivity(y: pd.Series, origins, test: pd.Series, y_train: pd.Series,
                        contexts=(168, 672, 1344, 4032, 8064)) -> pd.DataFrame:
    """How much history does Chronos-2 need? Re-run with different context lengths."""
    from .. import evaluation as E

    rows = []
    for ctx in contexts:
        fc, secs = chronos2_forecast(y, origins, context=ctx)
        fc = fc.reindex(test.index)
        row = E.evaluate(f"chronos2_ctx{ctx}", test, fc["forecast"], y_train)
        row.update({"context_hours": ctx, "context_weeks": ctx / 168, "seconds": secs,
                    "coverage80": E.coverage(test, fc["lo80"], fc["hi80"])})
        rows.append(row)
    return pd.DataFrame(rows)


def run_and_save(y: pd.Series, origins) -> pd.DataFrame:
    """Run both Chronos-2 variants and the context-length check; save the outputs.

    Called by scripts/run_chronos.py in its own Python process (see pipeline.py).
    """
    import json

    results = {}
    for name, cal in [("chronos2", False), ("chronos2_calendar", True)]:
        fc, secs = chronos2_forecast(y, origins, with_calendar=cal)
        fc.columns = [f"{name}_{c}" if c != "origin" else c for c in fc.columns]
        results[name] = (fc, secs)
    merged = results["chronos2"][0].join(results["chronos2_calendar"][0].drop(columns="origin"))
    C.ensure_dirs()
    merged.to_csv(C.FORECAST_DIR / "chronos2_forecasts.csv")
    test_index = merged.index
    context_sensitivity(y, origins, y.loc[test_index], y.loc[: test_index[0] - pd.Timedelta(hours=1)]) \
        .to_csv(C.METRICS_DIR / "chronos2_context_sensitivity.csv", index=False)
    with open(C.METRICS_DIR / "chronos2_runtime.json", "w") as fh:
        json.dump({k: v[1] for k, v in results.items()}, fh)
    return merged
