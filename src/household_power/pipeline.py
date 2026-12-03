"""End-to-end pipeline: data -> EDA -> models -> evaluation -> figures.

Run with ``python scripts/run_pipeline.py``. Every number and figure in the
report is produced here and saved under ``outputs/``.
"""

from __future__ import annotations

import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf

from . import config as C
from . import data as D
from . import eda as EDA
from . import evaluation as E
from . import plotting as P
from .models import benchmarks as B
from .models import feature_models as FM
from .models import sarimax as S

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Exogenous design matrices for SARIMAX
# ---------------------------------------------------------------------------
def calendar_exog(index: pd.DatetimeIndex, k_weekly: int = 3) -> pd.DataFrame:
    """Weekly Fourier terms + weekend dummy. The daily cycle is already handled
    by the seasonal (0,1,1)24 part, so only the weekly pattern is added here.
    These are known for any future hour, so the forecast stays a true forecast."""
    t = (index.dayofweek * 24 + index.hour).to_numpy()
    X = {}
    for k in range(1, k_weekly + 1):
        X[f"w_sin{k}"] = np.sin(2 * np.pi * k * t / C.WEEKLY_PERIOD)
        X[f"w_cos{k}"] = np.cos(2 * np.pi * k * t / C.WEEKLY_PERIOD)
    X["is_weekend"] = (index.dayofweek >= 5).astype(float)
    return pd.DataFrame(X, index=index)


def lagged_measured_exog(hourly: pd.DataFrame) -> pd.DataFrame:
    """Measured variables at the same hour yesterday (lag 24): known at the origin
    for every step of a 24-hour forecast."""
    return hourly[C.MEASURED_VARS].shift(24).add_suffix("_lag24")


# ---------------------------------------------------------------------------
# SARIMA stage
# ---------------------------------------------------------------------------
def run_sarima(y: pd.Series, hourly: pd.DataFrame, train: pd.Series, origins, force_grid: bool = False) -> dict:
    window = train.iloc[-C.SARIMA_TRAIN_WEEKS * C.WEEKLY_PERIOD:]
    grid_path = C.METRICS_DIR / "sarima_grid_search.csv"
    if grid_path.exists() and not force_grid:
        grid = pd.read_csv(grid_path)
    else:
        print("Running SARIMA grid search (slow)...")
        grid = S.grid_search(window)
        grid.to_csv(grid_path, index=False)

    best_per_d = grid.dropna(subset=["aic"]).sort_values("aic").groupby("d").head(1).sort_values("d")
    best_per_d.to_csv(C.METRICS_DIR / "sarima_best_per_d.csv", index=False)

    # d = 0: after seasonal differencing (D=1) ADF and KPSS both indicate
    # stationarity, and an extra regular difference over-differences (see report)
    order = S.select_order(grid, d=0)
    # Second stage: with (p, d, q) fixed, compare seasonal (P, 1, Q) by AIC
    seasonal = S.seasonal_check(window, order)
    seasonal.to_csv(C.METRICS_DIR / "sarima_seasonal_check.csv", index=False)
    best_seasonal = seasonal.iloc[0]["seasonal_order"]          # e.g. "(1,1,1)24"
    P_, D_, Q_ = (int(v) for v in best_seasonal[1:6].split(","))
    seasonal_order = (P_, D_, Q_, C.DAILY_PERIOD)

    t0 = time.time()
    res = S.fit_sarimax(window, order, seasonal_order=seasonal_order)
    fit_seconds = time.time() - t0
    with open(C.METRICS_DIR / "sarima_summary.txt", "w") as fh:
        fh.write(str(res.summary()))
    diag = S.residual_diagnostics(res)
    diag.to_csv(C.METRICS_DIR / "sarima_residual_tests.csv", index=False)
    fc = S.rolling_forecasts(res, y, origins, window_start=window.index[0])

    out = {"order": order, "seasonal_order": seasonal_order, "res": res, "fc": fc, "grid": grid, "diag": diag, "fit_seconds": fit_seconds}

    # --- SARIMAX variants (Part 5) -------------------------------------------
    variants = {
        "sarimax_calendar": calendar_exog(hourly.index),
        "sarimax_lagged_measured": lagged_measured_exog(hourly),
        "sarimax_measured_conditional": hourly[C.MEASURED_VARS],  # realised future values!
    }
    out["variants"] = {}
    rows = [{"model": "sarima", "aic": res.aic, "bic": res.bic, "exog": "none"}]
    for name, X in variants.items():
        X = X.loc[y.index]
        r = S.fit_sarimax(window, order, exog_train=X.loc[window.index], seasonal_order=seasonal_order)
        f = S.rolling_forecasts(r, y, origins, exog=X, window_start=window.index[0])
        out["variants"][name] = {"res": r, "fc": f}
        rows.append({"model": name, "aic": r.aic, "bic": r.bic, "exog": ", ".join(X.columns)})
    pd.DataFrame(rows).to_csv(C.METRICS_DIR / "sarimax_variants_aic.csv", index=False)
    return out


def fig_sarima_diagnostics(res, name="07_sarima_residuals") -> None:
    resid = pd.Series(res.resid).iloc[C.DAILY_PERIOD + 1:]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    axes[0].plot(resid.index, resid.values, color=P.PALETTE[0], lw=0.5)
    axes[0].set_title("(a) Residuals over time")
    axes[0].set_ylabel("kW")
    axes[0].tick_params(axis="x", labelrotation=30)
    plot_acf(resid, lags=72, ax=axes[1], markersize=2, color=P.PALETTE[0],
             vlines_kwargs={"colors": P.PALETTE[0], "lw": 0.8})
    axes[1].set_ylim(-0.3, 1.05)
    axes[1].set_title("(b) Residual ACF")
    axes[1].set_xlabel("Lag (hours)")
    from scipy import stats
    axes[2].hist(resid, bins=60, density=True, color=P.PALETTE[0], alpha=0.7)
    xs = np.linspace(resid.min(), resid.max(), 200)
    axes[2].plot(xs, stats.norm.pdf(xs, resid.mean(), resid.std()), color=P.ACTUAL_COLOR, lw=1.2, label="Normal fit")
    axes[2].set_title("(c) Residual distribution")
    axes[2].legend()
    fig.tight_layout()
    P.save(fig, name)


# ---------------------------------------------------------------------------
# Foundation model stage (optional dependency)
# ---------------------------------------------------------------------------
def run_foundation(y: pd.Series, origins) -> dict:
    # y must end at the test end; forecasts only use data before each origin
    """Run Chronos-2 if available; otherwise load cached forecasts (e.g. produced
    in Google Colab with notebooks/06_foundation_model.ipynb)."""
    cache = C.FORECAST_DIR / "chronos2_forecasts.csv"
    try:
        from .models import foundation as FMOD

        results = {}
        for name, cal in [("chronos2", False), ("chronos2_calendar", True)]:
            fc, secs = FMOD.chronos2_forecast(y, origins, with_calendar=cal)
            fc.columns = [f"{name}_{c}" if c != "origin" else c for c in fc.columns]
            results[name] = (fc, secs)
        merged = results["chronos2"][0].join(results["chronos2_calendar"][0].drop(columns="origin"))
        merged.to_csv(cache)
        test_index = merged.index
        FMOD.context_sensitivity(y, origins, y.loc[test_index], y.loc[: test_index[0] - pd.Timedelta(hours=1)]) \
            .to_csv(C.METRICS_DIR / "chronos2_context_sensitivity.csv", index=False)
        json.dump({k: v[1] for k, v in results.items()}, open(C.METRICS_DIR / "chronos2_runtime.json", "w"))
        return {"fc": merged, "source": "run"}
    except Exception as err:  # noqa: BLE001
        if cache.exists():
            print(f"Chronos-2 not run here ({type(err).__name__}); using cached forecasts.")
            return {"fc": pd.read_csv(cache, index_col=0, parse_dates=True), "source": "cache"}
        print(f"Chronos-2 unavailable and no cache found ({err}). Skipping foundation model.")
        return {"fc": None, "source": None}


# ---------------------------------------------------------------------------
# Figures for the comparison
# ---------------------------------------------------------------------------
def fig_benchmarks(y, test, bench) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    P.plot_forecast_panel(ax, y.loc[test.index[0] - pd.Timedelta(days=3): test.index[0] - pd.Timedelta(hours=1)],
                          test, {c: bench[c] for c in bench.columns},
                          "Benchmark forecasts over the 14-day test period (each day forecast from its midnight origin)")
    ax.legend(ncol=4, loc="upper left")
    fig.tight_layout()
    P.save(fig, "08_benchmarks_test_period")


def fig_final_day(y, test, fc_all, intervals) -> None:
    """The last 24 hours of the available data: all main models."""
    day = test.index[-C.HORIZON:]
    hist = y.loc[day[0] - pd.Timedelta(days=1): day[0] - pd.Timedelta(hours=1)]
    groups = [
        ("(a) Benchmarks", ["seasonal_naive_daily", "seasonal_naive_weekly", "mean"], {}),
        ("(b) SARIMA / SARIMAX (80% interval: SARIMA)",
         ["seasonal_naive_weekly", "sarima", "sarimax_calendar"], {"sarima": intervals["sarima"]}),
        ("(c) XGBoost and Chronos-2 (80% interval: Chronos-2)",
         ["seasonal_naive_weekly", "xgboost"] + (["chronos2"] if "chronos2" in fc_all else []),
         {"chronos2": intervals["chronos2"]} if "chronos2" in intervals else {}),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.0), sharex=True)
    for ax, (title, models, ints) in zip(axes, groups):
        iv = {m: (lo.loc[day], hi.loc[day], f"{P.pretty(m)} 80% PI") for m, (lo, hi) in ints.items()}
        P.plot_forecast_panel(ax, hist, test.loc[day], {m: fc_all[m].loc[day] for m in models}, title, iv)
        ax.legend(ncol=3, loc="upper left")
    fig.suptitle("Forecasts for the final 24 hours of the data (Thu 25 Nov 2010), origin 00:00", y=1.0)
    fig.tight_layout()
    P.save(fig, "10_final_day_forecasts")


def fig_test_period(test, fc_all, models, name, title) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(test.index, test.values, color=P.ACTUAL_COLOR, lw=1.6, label="Actual")
    for m in models:
        ax.plot(test.index, fc_all[m].values, color=P.color(m), lw=1.2, label=P.pretty(m))
    for o in test.index[::24]:
        ax.axvline(o, color="#dddddd", lw=0.6, zorder=0)
    ax.set_ylabel("Global active power (kW)")
    ax.set_title(title)
    ax.legend(ncol=len(models) + 1, loc="upper left")
    ax.set_ylim(0, test.max() * 1.25)
    fig.tight_layout()
    P.save(fig, name)


def fig_error_diagnostics(fc_all, test, models) -> None:
    by_hour = E.errors_by(fc_all[models], test, "hour")
    daily = E.daily_errors(fc_all[models], test)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for m in models:
        axes[0].plot(by_hour.index, by_hour[m], color=P.color(m), marker="o", ms=2.5, label=P.pretty(m))
        axes[1].plot(range(len(daily)), daily[m], color=P.color(m), marker="o", ms=2.5)
    axes[0].set_title("(a) MAE by hour of day")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("MAE (kW)")
    axes[0].set_xticks([0, 6, 12, 18, 23])
    axes[1].set_title("(b) RMSE by forecast day")
    axes[1].set_xticks(range(len(daily)), [d.strftime("%d") for d in daily.index], fontsize=7)
    axes[1].set_xlabel("Day of Nov 2010")
    err = fc_all[models].sub(test, axis=0)
    bp = axes[2].boxplot([err[m] for m in models], vert=True, widths=0.6, showfliers=False,
                         patch_artist=True, medianprops={"color": P.ACTUAL_COLOR})
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(P.color(m))
        patch.set_alpha(0.55)
    axes[2].set_xticks(range(1, len(models) + 1), [P.pretty(m).split(" (")[0] for m in models], rotation=30, fontsize=7.5)
    axes[2].axhline(0, color="#666666", lw=0.8)
    axes[2].set_title("(c) Error distribution (forecast - actual)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(models), bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    P.save(fig, "12_error_diagnostics")


def fig_metric_bars(table, reference) -> None:
    ref = table.loc[table.model == reference]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    P.bar_metric(axes[0], table, "RMSE", ref["RMSE"].item())
    P.bar_metric(axes[1], table, "MASE", ref["MASE"].item())
    axes[1].set_yticklabels([])
    axes[0].set_title("Test RMSE (kW); dashed = strongest benchmark")
    axes[1].set_title("Test MASE; dashed = strongest benchmark")
    fig.tight_layout()
    P.save(fig, "11_metric_comparison")


def fig_xgb(abl, imp, perm) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    s = abl["scores"]
    x = np.arange(len(s))
    axes[0].bar(x - 0.2, s["validation_RMSE"], 0.4, color=P.PALETTE[0], label="Validation")
    axes[0].bar(x + 0.2, s["test_RMSE"], 0.4, color=P.PALETTE[1], label="Test")
    axes[0].set_xticks(x, [n.replace(" (+future measured)", "\n(oracle)") for n in s["feature_set"]], rotation=35, fontsize=7.5)
    axes[0].set_title("(a) XGBoost RMSE by feature set")
    axes[0].set_ylabel("RMSE (kW)")
    axes[0].set_ylim(0, 1.0)
    axes[0].legend(ncol=2, loc="upper right")
    axes[0].grid(axis="x", visible=False)
    g = imp.groupby("group")["share"].sum().sort_values()
    axes[1].barh(g.index, g.values, color=P.PALETTE[2], height=0.6)
    axes[1].set_title("(b) Share of total gain by group\n(all true-forecast features)")
    axes[1].grid(axis="y", visible=False)
    perm = perm.sort_values("RMSE_increase")
    axes[2].barh(perm["group"], perm["RMSE_increase"], xerr=perm["RMSE_increase_sd"], color=P.PALETTE[2], height=0.6)
    axes[2].set_title("(c) Test RMSE increase when\ngroup is permuted (kW)")
    axes[2].grid(axis="y", visible=False)
    fig.tight_layout()
    P.save(fig, "09_xgboost_features")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_pipeline(skip_eda: bool = False, force_grid: bool = False) -> dict:
    C.ensure_dirs()
    P.set_style()
    timings = {}

    # 1. Data --------------------------------------------------------------
    hourly_full = D.load_hourly()
    hourly = hourly_full.loc[: C.TEST_END]
    y = hourly[C.TARGET]
    train, test = D.train_test_split(y)
    origins = D.forecast_origins(test.index)
    print(f"Train: {train.index[0]} -> {train.index[-1]} ({len(train)} h)")
    print(f"Test : {test.index[0]} -> {test.index[-1]} ({len(test)} h, {len(origins)} origins)")
    if not skip_eda:
        EDA.run_eda(hourly_full)

    # 2. Benchmarks ---------------------------------------------------------
    t0 = time.time()
    bench = B.rolling_benchmarks(y, origins)
    timings["benchmarks"] = time.time() - t0
    fig_benchmarks(y, test, bench)
    bench_table = E.comparison_table(bench, test, train, reference="seasonal_naive_weekly")
    reference = bench_table.sort_values("RMSE").iloc[0]["model"]
    bench_table = E.comparison_table(bench, test, train, reference=reference)
    bench_table.to_csv(C.METRICS_DIR / "benchmark_comparison.csv", index=False)
    print("Strongest benchmark (lowest RMSE):", reference)

    # 3-4. SARIMA / SARIMAX ----------------------------------------------------
    t0 = time.time()
    sar = run_sarima(y, hourly, train, origins, force_grid=force_grid)
    timings["sarima_fit_and_forecast"] = time.time() - t0
    timings["sarima_single_fit"] = sar["fit_seconds"]
    fig_sarima_diagnostics(sar["res"])

    # 5-6. XGBoost ----------------------------------------------------------
    t0 = time.time()
    abl = FM.run_ablation(hourly, test.index[0], origins)
    timings["xgboost_ablation_all_sets"] = time.time() - t0
    best_set = abl["best_set"]
    # Importance is measured on the richest true-forecast set so every group is present
    model, cols = abl["models"]["+submeter"]
    imp = FM.group_importance(model, cols)
    perm = FM.permutation_group_importance(model, cols, abl["test"])
    abl["scores"].to_csv(C.METRICS_DIR / "xgboost_ablation.csv", index=False)
    imp.to_csv(C.METRICS_DIR / "xgboost_feature_importance.csv", index=False)
    perm.to_csv(C.METRICS_DIR / "xgboost_permutation_group_importance.csv", index=False)
    fig_xgb(abl, imp, perm)

    # 7. Chronos-2 ------------------------------------------------------------
    found = run_foundation(y, origins)

    # 8. Assemble and evaluate ---------------------------------------------
    fc_all = pd.DataFrame({"actual": test})
    fc_all = fc_all.join(bench)
    fc_all["sarima"] = sar["fc"]["forecast"].clip(lower=0)
    for name, v in sar["variants"].items():
        fc_all[name] = v["fc"]["forecast"].clip(lower=0)
    fc_all["xgboost"] = abl["preds"][best_set]
    if best_set != "calendar":
        fc_all["xgboost_calendar_only"] = abl["preds"]["calendar"]
    fc_all["xgboost_conditional"] = abl["preds"]["conditional (+future measured)"]
    intervals = {"sarima": (sar["fc"]["lo80"].clip(lower=0), sar["fc"]["hi80"])}
    if found["fc"] is not None:
        f = found["fc"].reindex(test.index)
        fc_all["chronos2"] = f["chronos2_forecast"]
        fc_all["chronos2_calendar"] = f["chronos2_calendar_forecast"]
        intervals["chronos2"] = (f["chronos2_lo80"], f["chronos2_hi80"])
    fc_all.to_csv(C.FORECAST_DIR / "all_forecasts.csv")
    sar["fc"].to_csv(C.FORECAST_DIR / "sarima_forecasts_with_intervals.csv")

    models = [c for c in fc_all.columns if c != "actual"]
    table = E.comparison_table(fc_all[models], test, train, reference=reference)
    table["true_forecast"] = ~table.model.str.contains("conditional")
    table.to_csv(C.METRICS_DIR / "model_comparison.csv", index=False)

    # Pairwise Diebold-Mariano tests between the main true-forecast models
    main_models = [m for m in ["seasonal_naive_weekly", "sarima", "xgboost", "chronos2"] if m in fc_all]
    dm_rows = []
    for i, a in enumerate(main_models):
        for b in main_models[i + 1:]:
            stat, p = E.diebold_mariano(test, fc_all[a], fc_all[b])
            dm_rows.append({"reference": a, "model": b, "DM_stat": stat, "p_value": p,
                            "better": b if stat > 0 else a})
    pd.DataFrame(dm_rows).to_csv(C.METRICS_DIR / "pairwise_dm_tests.csv", index=False)

    # Interval coverage
    cov_rows = []
    for lvl in (80, 95):
        cov_rows.append({"model": "sarima", "level": lvl,
                         "coverage": E.coverage(test, sar["fc"][f"lo{lvl}"], sar["fc"][f"hi{lvl}"]),
                         "mean_width": float((sar["fc"][f"hi{lvl}"] - sar["fc"][f"lo{lvl}"]).mean())})
    snw = B.benchmark_intervals(train, fc_all["seasonal_naive_weekly"], C.WEEKLY_PERIOD)
    cov_rows.append({"model": "seasonal_naive_weekly", "level": 80,
                     "coverage": E.coverage(test, snw.lo80, snw.hi80), "mean_width": float((snw.hi80 - snw.lo80).mean())})
    if "chronos2" in intervals:
        lo, hi = intervals["chronos2"]
        cov_rows.append({"model": "chronos2", "level": 80, "coverage": E.coverage(test, lo, hi),
                         "mean_width": float((hi - lo).mean())})
    pd.DataFrame(cov_rows).to_csv(C.METRICS_DIR / "interval_coverage.csv", index=False)

    # 9. Figures ---------------------------------------------------------------
    main = [m for m in ["seasonal_naive_weekly", "sarima", "xgboost", "chronos2"] if m in fc_all]
    fig_final_day(y, test, fc_all, intervals)
    fig_test_period(test, fc_all, main, "13_test_period_main_models",
                    "All 14 test days: strongest benchmark vs SARIMA, XGBoost and Chronos-2")
    fig_test_period(test, fc_all, ["sarima", "sarimax_measured_conditional", "xgboost_conditional"],
                    "14_conditional_forecasts",
                    "Conditional forecasts that use realised future measured variables (not genuine forecasts)")
    fig_error_diagnostics(fc_all, test, main)
    shown = [m for m in table.model if m not in ("xgboost_calendar_only",)]
    fig_metric_bars(table[table.model.isin(shown)], reference)

    E.errors_by(fc_all[models], test, "hour").to_csv(C.METRICS_DIR / "mae_by_hour.csv")
    E.daily_errors(fc_all[models], test).to_csv(C.METRICS_DIR / "rmse_by_day.csv")
    json.dump({**timings, "sarima_order": sar["order"], "sarima_seasonal_order": sar["seasonal_order"], "xgboost_best_set": best_set,
               "reference_benchmark": reference, "foundation_source": found["source"]},
              open(C.METRICS_DIR / "run_info.json", "w"), indent=2, default=str)

    print(table.round(3).to_string())
    return {"table": table, "forecasts": fc_all, "sarima": sar, "xgb": abl}
