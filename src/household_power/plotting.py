"""Shared plotting style and figure helpers.

A fixed colour per model keeps every figure consistent: the same model is
always drawn in the same colour, and the observed data are always dark grey.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend so the pipeline runs without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

ACTUAL_COLOR = "#222222"
GRID_COLOR = "#e5e5e5"
# Colour-blind-checked categorical palette, assigned in fixed order
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

MODEL_COLORS = {
    "mean": "#9c9c9c",
    "naive": "#bdbdbd",
    "drift": "#7a7a7a",
    "seasonal_naive_daily": PALETTE[3],
    "seasonal_naive_weekly": PALETTE[1],
    "sarima": PALETTE[0],
    "sarimax_calendar": PALETTE[6],
    "sarimax_measured_conditional": PALETTE[7],
    "xgboost": PALETTE[2],
    "xgboost_conditional": PALETTE[4],
    "chronos2": PALETTE[5],
    "chronos2_calendar": "#7fbf8a",
    "sarimax_lagged_measured": "#9a8fe0",
    "xgboost_calendar_only": "#7fd9c6",
}

PRETTY = {
    "mean": "Mean",
    "naive": "Naive",
    "drift": "Drift",
    "seasonal_naive_daily": "Seasonal naive (daily)",
    "seasonal_naive_weekly": "Seasonal naive (weekly)",
    "sarima": "SARIMA",
    "sarimax_calendar": "SARIMAX (calendar exog)",
    "sarimax_measured_conditional": "SARIMAX (measured exog, conditional)",
    "xgboost": "XGBoost",
    "xgboost_conditional": "XGBoost (conditional)",
    "chronos2": "Chronos-2 (zero-shot)",
    "chronos2_calendar": "Chronos-2 + calendar covariates",
    "sarimax_lagged_measured": "SARIMAX (measured exog, lag 24 h)",
    "xgboost_calendar_only": "XGBoost (calendar only)",
}


def set_style() -> None:
    """Apply a clean, report-friendly matplotlib style."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.4,
        }
    )


def save(fig, name: str) -> None:
    """Save a figure into outputs/figures as PNG."""
    C.ensure_dirs()
    fig.savefig(C.FIGURE_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def pretty(name: str) -> str:
    return PRETTY.get(name, name)


def color(name: str) -> str:
    return MODEL_COLORS.get(name, "#444444")


def plot_forecast_panel(ax, history: pd.Series, actual: pd.Series, forecasts: dict, title: str,
                        intervals: dict | None = None) -> None:
    """Draw recent history, the actual test values and several forecasts on one axis."""
    ax.plot(history.index, history.values, color="#9c9c9c", lw=1.0, label="History")
    ax.plot(actual.index, actual.values, color=ACTUAL_COLOR, lw=1.8, label="Actual")
    for name, fc in forecasts.items():
        ax.plot(fc.index, fc.values, color=color(name), lw=1.6, label=pretty(name))
    if intervals:
        for name, (lo, hi, lab) in intervals.items():
            ax.fill_between(lo.index, lo.values, hi.values, color=color(name), alpha=0.18, lw=0, label=lab)
    ax.axvline(actual.index[0], color="#666666", ls=":", lw=1)
    ax.set_title(title)
    ax.set_ylabel("Global active power (kW)")
    ax.set_ylim(bottom=0)


def bar_metric(ax, df: pd.DataFrame, metric: str, reference: float | None = None) -> None:
    """Horizontal bar chart of one metric, best model at the top."""
    d = df.sort_values(metric, ascending=False)
    ax.barh([pretty(m) for m in d["model"]], d[metric], color=[color(m) for m in d["model"]], height=0.6)
    for y, v in enumerate(d[metric]):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=8)
    if reference is not None:
        ax.axvline(reference, color="#666666", ls="--", lw=1)
    ax.set_xlabel(metric)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, d[metric].max() * 1.18)


def hour_of_day_profile(series: pd.Series) -> pd.DataFrame:
    """Mean demand by hour of day split into weekday / weekend."""
    frame = pd.DataFrame({"y": series, "hour": series.index.hour,
                          "weekend": np.where(series.index.dayofweek >= 5, "Weekend", "Weekday")})
    return frame.pivot_table(index="hour", columns="weekend", values="y", aggfunc="mean")
