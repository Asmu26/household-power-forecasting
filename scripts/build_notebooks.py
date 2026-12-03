"""Generate the explanatory notebooks in notebooks/ from the src package.

The notebooks are thin: all logic lives in src/household_power so that the
notebooks, the pipeline script and the tests share exactly the same code.
Re-create and execute them with:

    python scripts/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = """# Make the src/ package importable (works locally and in Google Colab after cloning)
import sys, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
pd.set_option("display.width", 160, "display.max_columns", 20, "display.precision", 4)

from household_power import config as C, data as D, evaluation as E, plotting as P
P.set_style()
%matplotlib inline"""

SPLIT = """hourly = D.load_hourly().loc[:C.TEST_END]
y = hourly[C.TARGET]
train, test = D.train_test_split(y)
origins = D.forecast_origins(test.index)
print(f"Train: {train.index[0]} -> {train.index[-1]}  ({len(train)} hours)")
print(f"Test : {test.index[0]} -> {test.index[-1]}  ({len(test)} hours, {len(origins)} daily origins)")"""


def show(name: str) -> str:
    return f'display(Image(filename=str(C.FIGURE_DIR / "{name}.png")))'


NOTEBOOKS = {
    "01_data_download_and_cleaning": [
        ("md", "# 1. Data download and cleaning\n\nDownloads the UCI *Individual Household Electric Power "
               "Consumption* data (one-minute readings, Dec 2006 - Nov 2010), parses the timestamp, audits "
               "missing values and resamples to hourly means. See `src/household_power/data.py`."),
        ("code", SETUP),
        ("code", "minute = D.load_minute_data()\nprint(minute.shape)\nminute.head()"),
        ("md", "## Missing values\nMissing readings are coded `?` in the file. Every calendar minute is present, "
               "but about 1.25% of measurements are missing, mostly in a few long outages."),
        ("code", "D.missingness_report(minute).T"),
        ("md", "## Hourly resampling and gap filling\n* hourly mean of the valid minutes; hours with fewer than "
               "30 valid minutes are treated as missing\n* gaps of up to 3 h: linear (time) interpolation\n"
               "* longer gaps: value from the same hour one week earlier (keeps the daily/weekly shape)\n"
               "* every filled hour is flagged in the `imputed` column"),
        ("code", "hourly_all = D.load_hourly(rebuild=True)\nprint(hourly_all.shape, 'imputed hours:', hourly_all.imputed.sum())\n"
                 "hourly_all.describe().T"),
        ("code", SPLIT + "\nprint('Imputed hours inside the test period:', hourly.loc[test.index, 'imputed'].sum())"),
    ],
    "02_exploratory_analysis": [
        ("md", "# 2. Exploratory analysis and stationarity\n\nTime-series components (trend, daily and weekly "
               "seasonality), rolling statistics, ADF/KPSS tests, ACF/PACF and differencing. "
               "See `src/household_power/eda.py`."),
        ("code", SETUP + "\nfrom household_power import eda as EDA"),
        ("code", "hourly_all = D.load_hourly()\nresults = EDA.run_eda(hourly_all)"),
        ("code", show("01_overview")), ("code", show("02_seasonal_profiles")),
        ("md", "## Decomposition (MSTL, periods 24 and 168)"),
        ("code", show("03_mstl_decomposition") + "\nresults['decomposition']"),
        ("code", show("04_rolling_stats")),
        ("md", "## Stationarity tests\nADF: H0 = unit root. KPSS: H0 = (level) stationary. "
               "Using both guards against the low power of either test alone."),
        ("code", "results['stationarity']"),
        ("md", "## ACF / PACF and differencing"),
        ("code", show("05_acf_pacf")),
        ("md", "## Other measured variables\n`Global_intensity` is almost a rescaled copy of the target "
               "(P = V x I x power factor), so its realised value cannot be used as a predictor of the future."),
        ("code", show("06_measured_vars") + "\nresults['correlations']"),
    ],
    "03_benchmark_models": [
        ("md", "# 3. Benchmark models\n\nMean, naive, daily and weekly seasonal naive and drift forecasts, each "
               "issued at midnight for the next 24 hours on each of the 14 test days."),
        ("code", SETUP + "\nfrom household_power.models import benchmarks as B"),
        ("code", SPLIT),
        ("code", "bench = B.rolling_benchmarks(y, origins)\n"
                 "table = E.comparison_table(bench, test, train, reference='seasonal_naive_weekly')\ntable"),
        ("code", show("08_benchmarks_test_period")),
    ],
    "04_sarimax_models": [
        ("md", "# 4-5. SARIMA and SARIMAX\n\n* exhaustive AIC grid over p = 0..6, d = 0..2, q = 0..6 with seasonal "
               "part (0,1,1)24 (run by `scripts/sarima_grid_search.py`, cached)\n* residual diagnostics\n"
               "* 24-hour forecasts with 80% / 95% intervals from each test origin\n"
               "* SARIMAX with calendar, lagged measured and (conditional) realised measured exogenous variables"),
        ("code", SETUP + "\nfrom household_power.models import sarimax as S\nfrom household_power import pipeline as PL"),
        ("code", SPLIT),
        ("md", "## Grid search results\nAIC is only comparable between models with the same `d`, so the best "
               "model is shown for each `d`. Only converged fits are eligible."),
        ("code", "grid = pd.read_csv(C.METRICS_DIR / 'sarima_grid_search.csv')\n"
                 "print('models fitted:', len(grid))\n"
                 "display(grid.dropna(subset=['aic']).sort_values('aic').groupby('d').head(3))\n"
                 "order = S.select_order(grid, d=0)\norder"),
        ("code", "pivot = grid[grid.d == 0].pivot(index='p', columns='q', values='aic')\n"
                 "(pivot - pivot.min().min()).round(1)  # AIC relative to the best d=0 model"),
        ("code", "sar = PL.run_sarima(y, hourly, train, origins)\nprint(sar['res'].summary())"),
        ("code", "display(pd.read_csv(C.METRICS_DIR / 'sarima_seasonal_check.csv'))\nsar['diag']"),
        ("code", "PL.fig_sarima_diagnostics(sar['res'])\n" + show("07_sarima_residuals")),
        ("code", "fc = sar['fc']\nfor lvl in (80, 95):\n    print(f'{lvl}% interval coverage:', "
                 "round(E.coverage(test, fc[f'lo{lvl}'], fc[f'hi{lvl}']), 3))\n"
                 "rows = [E.evaluate('sarima', test, fc['forecast'].clip(lower=0), train)]\n"
                 "for name, v in sar['variants'].items():\n"
                 "    rows.append(E.evaluate(name, test, v['fc']['forecast'].clip(lower=0), train))\n"
                 "display(pd.DataFrame(rows))\npd.read_csv(C.METRICS_DIR / 'sarimax_variants_aic.csv')"),
    ],
    "05_feature_based_models": [
        ("md", "# 5-6. Feature-based model (XGBoost, direct multi-horizon)\n\nOne row per (origin, step) pair, "
               "with every feature computed from data observed before the origin. Feature groups are added one "
               "at a time; the final feature set is chosen on a validation block (last 28 days of training), "
               "not on the test set."),
        ("code", SETUP + "\nfrom household_power.models import feature_models as FM\nfrom household_power import features as F"),
        ("code", SPLIT),
        ("code", "abl = FM.run_ablation(hourly, test.index[0], origins)\nprint('Selected on validation:', abl['best_set'])\nabl['scores']"),
        ("code", "model, cols = abl['models'][abl['best_set']]\nimp = FM.group_importance(model, cols)\n"
                 "display(imp.head(15))\nFM.permutation_group_importance(model, cols, abl['test'])"),
        ("code", show("09_xgboost_features")),
    ],
    "06_foundation_model": [
        ("md", "# 7. Foundation model: Chronos-2 (zero-shot)\n\nRuns locally or on Google Colab "
               "(`Runtime > Change runtime type > GPU` is optional; CPU takes about a minute). "
               "In Colab first run:\n```\n!git clone <this repo> && %cd household-power-forecasting\n"
               "!pip install -q chronos-forecasting xgboost\n```\nThe forecasts are saved to "
               "`outputs/forecasts/chronos2_forecasts.csv`, which the pipeline re-uses."),
        ("code", SETUP + "\nfrom household_power.models import foundation as FMOD"),
        ("code", SPLIT),
        ("code", "fc_uni, secs_uni = FMOD.chronos2_forecast(y, origins, with_calendar=False)\n"
                 "fc_cal, secs_cal = FMOD.chronos2_forecast(y, origins, with_calendar=True)\n"
                 "print(f'inference time: {secs_uni:.1f}s (target only), {secs_cal:.1f}s (with calendar covariates)')"),
        ("code", "rows = [E.evaluate('chronos2', test, fc_uni['forecast'].reindex(test.index), train),\n"
                 "        E.evaluate('chronos2_calendar', test, fc_cal['forecast'].reindex(test.index), train)]\n"
                 "display(pd.DataFrame(rows))\n"
                 "print('80% interval coverage:', round(E.coverage(test, fc_uni['lo80'].reindex(test.index), "
                 "fc_uni['hi80'].reindex(test.index)), 3))"),
        ("code", "fig, ax = plt.subplots(figsize=(10, 3.4))\n"
                 "P.plot_forecast_panel(ax, y.loc[test.index[0]-pd.Timedelta(days=2):test.index[0]-pd.Timedelta(hours=1)], test,\n"
                 "                      {'chronos2': fc_uni['forecast'].reindex(test.index)}, 'Chronos-2 zero-shot, 14 test days',\n"
                 "                      {'chronos2': (fc_uni['lo80'].reindex(test.index), fc_uni['hi80'].reindex(test.index), '80% interval')})\n"
                 "ax.legend(ncol=4, loc='upper left'); plt.show()"),
    ],
    "07_model_comparison": [
        ("md", "# 8. Model comparison\n\nReads the outputs of `python scripts/run_pipeline.py` "
               "(run that first). Positive DM statistic = more accurate than the strongest benchmark."),
        ("code", SETUP + "\nimport json"),
        ("code", "table = pd.read_csv(C.METRICS_DIR / 'model_comparison.csv')\n"
                 "print(json.load(open(C.METRICS_DIR / 'run_info.json')))\ntable"),
        ("code", "pd.read_csv(C.METRICS_DIR / 'interval_coverage.csv')"),
        ("code", show("11_metric_comparison")), ("code", show("10_final_day_forecasts")),
        ("code", show("13_test_period_main_models")), ("code", show("12_error_diagnostics")),
        ("code", show("14_conditional_forecasts")),
        ("code", "pd.read_csv(C.METRICS_DIR / 'rmse_by_day.csv', index_col=0).round(3)"),
    ],
}


def build() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                    for kind, src in cells]
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, NB_DIR / f"{name}.ipynb")
        print("wrote", name)


if __name__ == "__main__":
    build()
