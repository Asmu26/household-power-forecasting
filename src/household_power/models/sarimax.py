"""SARIMA / SARIMAX modelling.

Design
------
* Seasonal period s = 24 (daily cycle in hourly data).
* Two-stage AIC search (a full joint search would be 147 x 4 = 588 slow fits):
  1. the non-seasonal (p, d, q) is chosen by exhaustive AIC search over
     p = 0..6, d = 0..2, q = 0..6 (147 models) with the seasonal part held at
     (0, 1, 1) - the ACF of the seasonally differenced series has one large
     negative spike at lag 24, the signature of a seasonal MA(1);
  2. with (p, d, q) fixed, (P, 1, Q) for P, Q in {0, 1} are compared by AIC
     (``seasonal_check``) and the best is used for the final model.
* Important caveat: AIC values are only comparable between models with the
  same d, because differencing changes the data whose likelihood is being
  computed. We therefore report the best model for each d and choose d using
  the unit-root tests, then (p, q) by AIC within that d.
* The model is estimated once on the 8 weeks before the test period. For each
  of the 14 forecast origins the *same parameters* are re-applied to all data
  up to that origin (Kalman filter update, no re-estimation) and a 24-step
  forecast is produced. This mirrors how the model would be used in practice.
"""

from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .. import config as C

SEASONAL_ORDER = (0, 1, 1, C.DAILY_PERIOD)


def _fit(y, order, seasonal_order=SEASONAL_ORDER, exog=None, maxiter=60):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order,
                        enforce_stationarity=True, enforce_invertibility=True)
        return model.fit(disp=False, maxiter=maxiter)


def fit_one(args) -> dict:
    """Fit one (p, d, q) candidate; used by the parallel grid search."""
    y, order = args
    start = time.time()
    try:
        res = _fit(y, order)
        return {"p": order[0], "d": order[1], "q": order[2], "aic": res.aic, "bic": res.bic,
                "converged": bool(res.mle_retvals.get("converged", False)),
                "seconds": time.time() - start}
    except Exception as err:  # noqa: BLE001 - record failures rather than stop the grid
        return {"p": order[0], "d": order[1], "q": order[2], "aic": np.nan, "bic": np.nan,
                "converged": False, "seconds": time.time() - start, "error": str(err)[:80]}


def grid_search(y: pd.Series, n_jobs: int = 2) -> pd.DataFrame:
    """Exhaustive AIC grid over p, d, q with the seasonal part fixed."""
    from joblib import Parallel, delayed

    orders = list(itertools.product(C.SARIMA_P_RANGE, C.SARIMA_D_RANGE, C.SARIMA_Q_RANGE))
    # Run the slowest (largest) models first so the parallel workers stay balanced
    orders.sort(key=lambda o: -(o[0] + o[2] + o[1]))
    rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(fit_one)((y, o)) for o in orders)
    return pd.DataFrame(rows).sort_values("aic").reset_index(drop=True)


def refine_top(grid: pd.DataFrame, y: pd.Series, k: int = 6, n_jobs: int = 2) -> pd.DataFrame:
    """Re-estimate the k best non-converged candidates with many more optimiser
    iterations, so the final choice is not driven by a half-finished fit."""
    from joblib import Parallel, delayed

    todo = grid[~grid["converged"].astype(bool)].nsmallest(k, "aic")
    orders = [(int(r.p), int(r.d), int(r.q)) for r in todo.itertuples()]

    def refit(order):
        start = time.time()
        res = _fit(y, order, maxiter=500)
        return {"p": order[0], "d": order[1], "q": order[2], "aic": res.aic, "bic": res.bic,
                "converged": bool(res.mle_retvals.get("converged", False)),
                "seconds": time.time() - start, "refined": True}

    rows = Parallel(n_jobs=n_jobs)(delayed(refit)(o) for o in orders)
    out = grid.copy()
    out["refined"] = False
    for r in rows:
        mask = (out.p == r["p"]) & (out.d == r["d"]) & (out.q == r["q"])
        for key, val in r.items():
            out.loc[mask, key] = val
    return out.sort_values("aic").reset_index(drop=True)


def seasonal_check(y: pd.Series, order) -> pd.DataFrame:
    """Compare seasonal (P, D, Q) options for the chosen non-seasonal order."""
    rows = []
    for P_, Q_ in itertools.product([0, 1], [0, 1]):
        res = _fit(y, order, (P_, 1, Q_, C.DAILY_PERIOD))
        rows.append({"seasonal_order": f"({P_},1,{Q_})24", "aic": res.aic, "bic": res.bic})
    return pd.DataFrame(rows).sort_values("aic")


def select_order(grid: pd.DataFrame, d: int) -> tuple:
    """Best (p, d, q) by AIC among models with the given d whose optimiser converged."""
    ok = (grid["d"] == d) & grid["aic"].notna() & grid["converged"].astype(bool)
    best = grid[ok].sort_values("aic").iloc[0]
    return int(best.p), int(best.d), int(best.q)


def fit_sarimax(y_train: pd.Series, order, exog_train=None, seasonal_order=SEASONAL_ORDER):
    """Final estimation with more iterations than in the grid search."""
    return _fit(y_train, order, seasonal_order, exog=exog_train, maxiter=300)


def rolling_forecasts(res, y: pd.Series, origins, horizon: int = C.HORIZON, exog: pd.DataFrame | None = None,
                      window_start=None, alpha_levels=(0.2, 0.05)) -> pd.DataFrame:
    """24-step forecasts from each origin, re-using the fitted parameters.

    Parameters
    ----------
    res : fitted SARIMAXResults
    y : full target series (train + test)
    origins : forecast origin timestamps (first hour to be forecast)
    exog : exogenous data covering train and test (aligned to y)

    Returns a long DataFrame with the point forecast and 80% / 95% intervals.
    """
    out = []
    start = window_start if window_start is not None else res.model._index[0]
    for origin in origins:
        hist = y.loc[start: origin - pd.Timedelta(hours=1)]
        x_hist = exog.loc[hist.index] if exog is not None else None
        fidx = pd.date_range(origin, periods=horizon, freq=C.FREQ)
        x_fut = exog.loc[fidx] if exog is not None else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            applied = res.apply(hist, exog=x_hist)  # same parameters, updated state
            fc = applied.get_forecast(steps=horizon, exog=x_fut)
        frame = pd.DataFrame({"origin": origin, "forecast": fc.predicted_mean.values}, index=fidx)
        for a in alpha_levels:
            ci = fc.conf_int(alpha=a).values
            level = int(round((1 - a) * 100))
            frame[f"lo{level}"] = ci[:, 0]
            frame[f"hi{level}"] = ci[:, 1]
        out.append(frame)
    return pd.concat(out)


def residual_diagnostics(res, lags=(24, 48, 168)) -> pd.DataFrame:
    """Ljung-Box test on standardised residuals, plus skew/kurtosis."""
    from scipy import stats
    from statsmodels.stats.diagnostic import acorr_ljungbox

    resid = pd.Series(res.resid).iloc[C.DAILY_PERIOD + 1:]  # drop burn-in from differencing
    lb = acorr_ljungbox(resid, lags=list(lags), return_df=True)
    lb["lag"] = lb.index
    lb["skew"] = stats.skew(resid)
    lb["excess_kurtosis"] = stats.kurtosis(resid)
    lb["jarque_bera_p"] = stats.jarque_bera(resid).pvalue
    return lb.reset_index(drop=True)
