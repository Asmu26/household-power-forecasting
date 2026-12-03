"""Forecast accuracy metrics and statistical comparison.

Metrics
-------
MAE   mean absolute error (kW) - robust, same units as the data
RMSE  root mean squared error (kW) - penalises large misses (peaks)
MASE  MAE scaled by the in-sample MAE of the daily seasonal naive forecast
      (Hyndman & Koehler, 2006); < 1 means better than that naive method
Bias  mean(forecast - actual); > 0 means over-forecasting
Skill 1 - RMSE / RMSE(reference): percentage improvement on a benchmark
Coverage of prediction intervals, when a model produces them.

Diebold-Mariano test (with the Harvey, Leybourne & Newbold 1997 small-sample
correction) checks whether a model's loss differs significantly from the
benchmark's, allowing for the autocorrelation of multi-step errors.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


def mae(y, f) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y, f) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def bias(y, f) -> float:
    return float(np.mean(np.asarray(f) - np.asarray(y)))


def mase_scale(y_train: pd.Series, period: int = C.DAILY_PERIOD) -> float:
    """In-sample MAE of the seasonal naive method on the training data."""
    y = np.asarray(y_train, dtype=float)
    return float(np.mean(np.abs(y[period:] - y[:-period])))


def mase(y, f, y_train, period: int = C.DAILY_PERIOD) -> float:
    scale = mase_scale(y_train, period)
    return mae(y, f) / scale if scale > 0 else np.nan


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def evaluate(name: str, y_true: pd.Series, y_pred: pd.Series, y_train: pd.Series) -> dict:
    y_pred = y_pred.reindex(y_true.index)
    return {
        "model": name,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MASE": mase(y_true, y_pred, y_train),
        "Bias": bias(y_true, y_pred),
    }


def comparison_table(forecasts: pd.DataFrame, y_true: pd.Series, y_train: pd.Series,
                     reference: str) -> pd.DataFrame:
    """One row per model, plus skill and DM test against ``reference``."""
    rows = [evaluate(m, y_true, forecasts[m], y_train) for m in forecasts.columns]
    table = pd.DataFrame(rows)
    ref_rmse = table.loc[table.model == reference, "RMSE"].item()
    ref_mae = table.loc[table.model == reference, "MAE"].item()
    table["RMSE_skill_vs_ref_%"] = 100 * (1 - table["RMSE"] / ref_rmse)
    table["MAE_skill_vs_ref_%"] = 100 * (1 - table["MAE"] / ref_mae)
    dm = [diebold_mariano(y_true, forecasts[reference], forecasts[m]) if m != reference else (np.nan, np.nan)
          for m in table.model]
    table["DM_stat_vs_ref"] = [d[0] for d in dm]
    table["DM_p_vs_ref"] = [d[1] for d in dm]
    return table.sort_values("RMSE").reset_index(drop=True)


def diebold_mariano(y, f_ref, f_model, horizon: int = C.HORIZON, power: int = 2):
    """DM test of equal accuracy (squared-error loss by default).

    d_t = L(ref) - L(model): a positive statistic means the model is MORE
    accurate than the reference. A Newey-West long-run variance with
    (horizon - 1) lags accounts for overlapping multi-step errors; the HLN
    correction and a t-distribution are used for the p-value (two-sided).
    """
    y, a, b = (np.asarray(v, dtype=float) for v in (y, f_ref, f_model))
    d = np.abs(y - a) ** power - np.abs(y - b) ** power
    n = len(d)
    d_mean = d.mean()
    lag = horizon - 1
    gamma = [np.sum((d[k:] - d_mean) * (d[: n - k] - d_mean)) / n for k in range(lag + 1)]
    lrv = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    if lrv <= 0:
        return np.nan, np.nan
    dm = d_mean / np.sqrt(lrv / n)
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(np.abs(stat), df=n - 1)
    return float(stat), float(p)


def errors_by(forecasts: pd.DataFrame, y_true: pd.Series, by: str = "hour") -> pd.DataFrame:
    """MAE grouped by hour of day ('hour') or by forecast step ('step')."""
    err = forecasts.sub(y_true, axis=0).abs()
    if by == "hour":
        key = err.index.hour
    else:
        key = np.tile(np.arange(1, C.HORIZON + 1), len(err) // C.HORIZON)
    return err.groupby(key).mean()


def daily_errors(forecasts: pd.DataFrame, y_true: pd.Series) -> pd.DataFrame:
    """RMSE of each model for each of the forecast days (one per origin)."""
    sq = forecasts.sub(y_true, axis=0) ** 2
    return np.sqrt(sq.groupby(sq.index.date).mean())
