"""Exploratory analysis and stationarity testing.

Produces the figures and tables used in Part 1 of the report:

* overview of the full hourly series and the daily mean
* daily and weekly profiles (seasonality)
* STL / MSTL decomposition into trend, daily, weekly and remainder
* rolling mean / standard deviation (visual stationarity check)
* ADF and KPSS tests on the raw, first-differenced and seasonally
  differenced series
* ACF / PACF of the same transformations
* correlation between the target and the other measured variables
"""

from __future__ import annotations

import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.stattools import adfuller, kpss

from . import config as C
from . import plotting as P


# ---------------------------------------------------------------------------
# Stationarity tests
# ---------------------------------------------------------------------------
def adf_kpss(series: pd.Series, name: str) -> dict:
    """Run ADF (H0: unit root) and KPSS (H0: level-stationary) on one series.

    Reading the two together: ADF rejects + KPSS does not reject -> stationary;
    ADF does not reject + KPSS rejects -> non-stationary; both reject ->
    difference-stationary with remaining structure (e.g. seasonality).
    """
    x = series.dropna().to_numpy()
    # maxlag capped at 3 days of hourly lags to keep the test fast on 34k points
    adf_stat, adf_p, adf_lags, *_ = adfuller(x, autolag="AIC", maxlag=min(72, len(x) // 10))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS warns when p is outside its table
        kpss_stat, kpss_p, *_ = kpss(x, regression="c", nlags="auto")
    return {
        "series": name,
        "n": len(x),
        "ADF_stat": adf_stat,
        "ADF_p": adf_p,
        "ADF_lags": adf_lags,
        "KPSS_stat": kpss_stat,
        "KPSS_p": kpss_p,
        "ADF_says": "stationary" if adf_p < 0.05 else "unit root",
        "KPSS_says": "stationary" if kpss_p >= 0.05 else "non-stationary",
    }


def stationarity_table(y: pd.Series) -> pd.DataFrame:
    """Test the target and its standard transformations.

    Two scales are tested: the full hourly series and the daily-mean series,
    because the long-run (annual) behaviour only shows clearly in daily data.
    """
    daily = y.resample("D").mean()
    rows = [
        adf_kpss(y, "Hourly, level"),
        adf_kpss(y.diff(1), "Hourly, first difference (d=1)"),
        adf_kpss(y.diff(C.DAILY_PERIOD), "Hourly, seasonal difference (D=1, s=24)"),
        adf_kpss(y.diff(C.DAILY_PERIOD).diff(1), "Hourly, d=1 and D=1 (s=24)"),
        adf_kpss(daily, "Daily mean, level"),
        adf_kpss(daily.diff(1), "Daily mean, first difference"),
        adf_kpss(daily.diff(7), "Daily mean, weekly difference"),
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_overview(h: pd.DataFrame) -> None:
    """Full series (hourly + daily + 30-day rolling mean) and a zoomed fortnight."""
    y = h[C.TARGET]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.8))
    ax = axes[0]
    ax.plot(y.index, y.values, color="#c9c9c9", lw=0.3, label="Hourly mean")
    ax.plot(y.resample("D").mean(), color=P.PALETTE[0], lw=0.9, label="Daily mean")
    ax.plot(y.rolling(24 * 30, center=True).mean(), color=P.PALETTE[7], lw=1.8, label="30-day rolling mean")
    imp = h.index[h["imputed"] == 1]
    ax.scatter(imp, np.full(len(imp), -0.3), marker="|", color=P.PALETTE[1], s=25, label="Imputed hour")
    ax.set_ylim(-0.5, 7.6)
    ax.set_title("(a) Global active power, Dec 2006 - Nov 2010")
    ax.set_ylabel("kW")
    ax.legend(ncol=4, loc="upper right")

    ax = axes[1]
    seg = y.loc["2010-10-25":"2010-11-07"]
    ax.plot(seg.index, seg.values, color=P.ACTUAL_COLOR, lw=1)
    for d in pd.date_range(seg.index[0], seg.index[-1], freq="D"):
        if d.dayofweek >= 5:
            ax.axvspan(d, d + pd.Timedelta(days=1), color="#eeeeee", lw=0)
    ax.set_title("(b) Two-week zoom (25 Oct - 7 Nov 2010); weekends shaded")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.set_ylabel("kW")
    fig.tight_layout()
    P.save(fig, "01_overview")


def fig_seasonal_profiles(h: pd.DataFrame) -> None:
    """Hour-of-day, day-of-week and month-of-year profiles."""
    y = h[C.TARGET]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    prof = P.hour_of_day_profile(y)
    axes[0].plot(prof.index, prof["Weekday"], color=P.PALETTE[0], marker="o", ms=3, label="Weekday")
    axes[0].plot(prof.index, prof["Weekend"], color=P.PALETTE[1], marker="o", ms=3, label="Weekend")
    axes[0].set_xticks([0, 6, 12, 18, 23])
    axes[0].set_title("(a) Mean by hour of day")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("kW")
    axes[0].legend()

    dow = y.groupby(y.index.dayofweek).mean()
    axes[1].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], dow.values, color=P.PALETTE[0], width=0.6)
    axes[1].set_title("(b) Mean by day of week")
    axes[1].grid(axis="x", visible=False)

    month = y.groupby(y.index.month).mean()
    axes[2].bar(range(1, 13), month.values, color=P.PALETTE[0], width=0.6)
    axes[2].set_xticks(range(1, 13), list("JFMAMJJASOND"))
    axes[2].set_title("(c) Mean by month")
    axes[2].grid(axis="x", visible=False)
    fig.tight_layout()
    P.save(fig, "02_seasonal_profiles")


def fig_decomposition(h: pd.DataFrame) -> pd.DataFrame:
    """MSTL decomposition (daily + weekly seasonality) on the last 8 weeks
    before the test period. Returns the variance share of each component."""
    y = h[C.TARGET].loc["2010-09-17":"2010-11-11"]
    res = MSTL(y, periods=(C.DAILY_PERIOD, C.WEEKLY_PERIOD), stl_kwargs={"robust": True}).fit()
    comps = {
        "Observed": res.observed,
        "Trend": res.trend,
        "Daily seasonal (24 h)": res.seasonal["seasonal_24"],
        "Weekly seasonal (168 h)": res.seasonal["seasonal_168"],
        "Remainder": res.resid,
    }
    fig, axes = plt.subplots(5, 1, figsize=(10, 6.8), sharex=True)
    for ax, (name, s) in zip(axes, comps.items()):
        ax.plot(s.index, s.values, color=P.ACTUAL_COLOR if name == "Observed" else P.PALETTE[0], lw=0.8)
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8.5)
    axes[0].set_title("MSTL decomposition, 8 weeks before the test period (kW)")
    fig.tight_layout()
    P.save(fig, "03_mstl_decomposition")

    var_obs = np.var(res.observed)
    share = pd.DataFrame(
        {"component": list(comps)[1:],
         "variance": [np.var(s) for s in list(comps.values())[1:]]}
    )
    share["share_of_observed_variance"] = share["variance"] / var_obs
    # Strength of seasonality (Wang, Smith & Hyndman 2006): 1 - Var(R)/Var(S+R)
    for key, col in [("daily", "seasonal_24"), ("weekly", "seasonal_168")]:
        strength = max(0.0, 1 - np.var(res.resid) / np.var(res.seasonal[col] + res.resid))
        share.loc[len(share)] = [f"Seasonal strength ({key})", np.nan, strength]
    strength_t = max(0.0, 1 - np.var(res.resid) / np.var(res.trend + res.resid))
    share.loc[len(share)] = ["Trend strength", np.nan, strength_t]
    return share


def fig_rolling_stats(h: pd.DataFrame) -> None:
    """30-day rolling mean and std to show changing level and variance."""
    y = h[C.TARGET]
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.plot(y.rolling(24 * 30).mean(), color=P.PALETTE[0], label="Rolling mean (30 days)")
    ax.plot(y.rolling(24 * 30).std(), color=P.PALETTE[1], label="Rolling std (30 days)")
    ax.set_ylabel("kW")
    ax.set_title("Rolling statistics: level and variance move together with the annual cycle")
    ax.legend()
    fig.tight_layout()
    P.save(fig, "04_rolling_stats")


def fig_acf_pacf(h: pd.DataFrame) -> None:
    """ACF/PACF for level, first difference and seasonal difference (training data only)."""
    y = h[C.TARGET].loc[:"2010-11-11"].iloc[-24 * 7 * 8:]
    series = {
        "Level": y,
        "First difference (d=1)": y.diff().dropna(),
        "Seasonal difference (D=1, s=24)": y.diff(24).dropna(),
    }
    fig, axes = plt.subplots(3, 2, figsize=(10, 7))
    for row, (name, s) in enumerate(series.items()):
        plot_acf(s, lags=24 * 7 + 2, ax=axes[row, 0], markersize=2, color=P.PALETTE[0],
                 vlines_kwargs={"colors": P.PALETTE[0], "lw": 0.8})
        plot_pacf(s, lags=72, ax=axes[row, 1], method="ywm", markersize=2, color=P.PALETTE[0],
                  vlines_kwargs={"colors": P.PALETTE[0], "lw": 0.8})
        axes[row, 0].set_title(f"ACF - {name}")
        axes[row, 1].set_title(f"PACF - {name}")
        for ax in axes[row]:
            ax.set_ylim(-0.6, 1.05)
        for lag in (24, 48, 72, 96, 120, 144, 168):
            axes[row, 0].axvline(lag, color="#cccccc", lw=0.6, zorder=0)
    axes[2, 0].set_xlabel("Lag (hours)")
    axes[2, 1].set_xlabel("Lag (hours)")
    fig.tight_layout()
    P.save(fig, "05_acf_pacf")


def correlation_table(h: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of the target with the other measured variables,
    both contemporaneous and lagged by 24 h (what is actually available)."""
    cols = C.MEASURED_VARS + C.SUBMETER_VARS
    rows = []
    for c in cols:
        rows.append({
            "variable": c,
            "corr_same_hour": h[C.TARGET].corr(h[c]),
            "corr_lag_24h": h[C.TARGET].corr(h[c].shift(24)),
        })
    return pd.DataFrame(rows)


def fig_measured_vars(h: pd.DataFrame) -> None:
    """Scatter of target vs Global_intensity and Voltage: shows the near-identity
    P ~ V*I that makes Global_intensity a leakage risk."""
    s = h.sample(5000, random_state=C.RANDOM_STATE)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, c in zip(axes, C.MEASURED_VARS):
        ax.scatter(s[c], s[C.TARGET], s=2, alpha=0.35, color=P.PALETTE[0])
        ax.set_xlabel(c)
        r = h[C.TARGET].corr(h[c])
        ax.set_title(f"r = {r:.3f}")
    axes[0].set_ylabel("Global active power (kW)")
    fig.tight_layout()
    P.save(fig, "06_measured_vars")


def run_eda(h: pd.DataFrame) -> dict:
    """Run every EDA step, save figures and tables, return the tables."""
    P.set_style()
    fig_overview(h)
    fig_seasonal_profiles(h)
    share = fig_decomposition(h)
    fig_rolling_stats(h)
    fig_acf_pacf(h)
    fig_measured_vars(h)
    stat = stationarity_table(h[C.TARGET].loc[:"2010-11-11"])
    corr = correlation_table(h)
    stat.to_csv(C.METRICS_DIR / "stationarity_tests.csv", index=False)
    share.to_csv(C.METRICS_DIR / "decomposition_strength.csv", index=False)
    corr.to_csv(C.METRICS_DIR / "correlations.csv", index=False)
    return {"stationarity": stat, "decomposition": share, "correlations": corr}
