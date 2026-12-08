# Household Power Consumption Forecasting

A reproducible time-series forecasting case study on the **UCI Individual Household Electric Power Consumption** dataset. It forecasts the next **24 hours** of household electricity demand (`Global_active_power`, hourly mean in kW) and compares:

- simple benchmarks
- SARIMA / SARIMAX
- a feature-based gradient-boosting model (XGBoost)
- a pre-trained time-series foundation model (Chronos-2, zero-shot)

All of them are evaluated on exactly the same rolling test design.

## Headline results

Test period: 12–25 Nov 2010. There are 14 daily forecast origins at 00:00, and each forecasts the next 24 h, giving 336 test hours. MASE is scaled by the in-sample daily seasonal naive error. DM is the Diebold–Mariano test against the strongest benchmark, the weekly seasonal naive.

| Model | MAE (kW) | RMSE (kW) | MASE | Bias | RMSE skill vs weekly s-naive | DM p |
|---|---|---|---|---|---|---|
| Chronos-2 (zero-shot, target only) | 0.400 | 0.609 | 0.626 | −0.069 | 26.8% | 0.003 |
| Chronos-2 + calendar covariates | 0.402 | 0.607 | 0.630 | −0.079 | 27.0% | 0.004 |
| XGBoost (direct multi-horizon) | 0.468 | 0.630 | 0.732 | +0.147 | 24.3% | 0.002 |
| SARIMA(6,0,6)(1,1,1)₂₄ | 0.446 | 0.648 | 0.697 | −0.027 | 22.1% | 0.025 |
| SARIMAX (lag-24 h measured exog) | 0.447 | 0.651 | 0.699 | −0.039 | 21.8% | 0.030 |
| SARIMAX (calendar exog) | 0.452 | 0.652 | 0.707 | −0.027 | 21.7% | 0.026 |
| **Seasonal naive (weekly)**, strongest benchmark | 0.573 | 0.832 | 0.897 | +0.063 | 0% | – |
| Mean | 0.678 | 0.838 | 1.061 | −0.098 | −0.7% | 0.95 |
| Seasonal naive (daily) | 0.585 | 0.906 | 0.915 | +0.017 | −8.8% | 0.46 |
| Naive / Drift | 0.809 | 1.094 | 1.266 | −0.63 | −31% | 0.01 |
| *SARIMAX with realised future measured variables (conditional)* | *0.016* | *0.028* | *0.025* | – | *not a real forecast* | – |

The conditional rows use the realised `Global_intensity` of the hour being forecast. Since active power ≈ voltage × current, that model is effectively reading the answer. It is reported only to show the data-leakage problem.

The full table is in `outputs/metrics/model_comparison.csv`, and the discussion is in the report.

## Repository structure

```text
household-power-forecasting/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/             # downloaded zip + txt (not committed)
│   ├── interim/
│   └── processed/       # household_power_hourly.csv (recreated by the pipeline)
├── notebooks/
│   ├── 01_data_download_and_cleaning.ipynb
│   ├── 02_exploratory_analysis.ipynb     # components, ADF/KPSS, ACF/PACF, differencing
│   ├── 03_benchmark_models.ipynb
│   ├── 04_sarimax_models.ipynb           # AIC grid, residual checks, intervals, exog variants
│   ├── 05_feature_based_models.ipynb     # XGBoost + feature-group ablation
│   ├── 06_foundation_model.ipynb         # Chronos-2 (runs locally or in Colab)
│   └── 07_model_comparison.ipynb
├── src/household_power/
│   ├── config.py        # every path and design constant
│   ├── data.py          # download, parsing, missing values, resampling, split
│   ├── eda.py           # plots, MSTL decomposition, stationarity tests
│   ├── features.py      # leakage-safe direct multi-horizon features
│   ├── evaluation.py    # MAE, RMSE, MASE, bias, coverage, Diebold-Mariano
│   ├── plotting.py      # shared style and colours
│   ├── pipeline.py      # end-to-end orchestration
│   └── models/
│       ├── benchmarks.py
│       ├── sarimax.py
│       ├── feature_models.py
│       └── foundation.py
├── scripts/
│   ├── download_data.py
│   ├── sarima_grid_search.py   # the 147-model AIC search (slow; cached)
│   ├── sarima_seasonal_sensitivity.py
│   ├── run_chronos.py          # Chronos-2 in its own process (called by the pipeline)
│   ├── run_pipeline.py         # main entry point
│   └── build_notebooks.py
├── outputs/
│   ├── figures/     # every figure in the report
│   ├── forecasts/   # all_forecasts.csv, SARIMA intervals, Chronos-2 quantiles
│   └── metrics/     # every table in the report
└── tests/
    └── test_core.py
```

Reusable logic lives in `src/`. The notebooks call those functions and show the results, so the notebooks, the pipeline and the tests all run the same code.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10+ is required (the code was developed with Python 3.13). The pipeline runs Chronos-2 in a separate Python process via `scripts/run_chronos.py`, because loading PyTorch and XGBoost in the same process can crash Python on macOS (their OpenMP libraries conflict). Chronos-2 needs `torch` and `chronos-forecasting`, and it downloads about 480 MB of weights from Hugging Face the first time it is used. The pipeline still runs without them: it prints a message and skips the foundation model, or it re-uses `outputs/forecasts/chronos2_forecasts.csv` if that file exists.

### Google Colab

```python
!git clone <your-repo-url>
%cd household-power-forecasting
!pip install -q -r requirements.txt
!python scripts/run_pipeline.py
```

## Running

```bash
python scripts/download_data.py          # optional; the pipeline downloads the data if needed
python scripts/sarima_grid_search.py     # optional; ~35 min, result cached in outputs/metrics
python scripts/run_pipeline.py           # ~20 min on 2 CPU cores (mostly SARIMA fitting)
python scripts/sarima_seasonal_sensitivity.py   # (0,1,1)24 vs (1,1,1)24 test accuracy (report, Q2)
pytest                                    # unit tests

# re-generate and execute the notebooks
python scripts/build_notebooks.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

The data are downloaded from the UCI repository. If UCI cannot be reached, the code falls back to an unmodified mirror of the same zip file.

## Method summary

| Step | Choice | Why |
|---|---|---|
| Resampling | Hourly mean; hours with fewer than 30 valid minutes are set to missing | Keeps SARIMA tractable; prevents one or two readings from standing in for a whole hour |
| Missing data (1.25% of minutes) | Gaps of 3 h or less are interpolated; longer gaps take the same hour from the previous week, and every filled hour is flagged | Six outages last more than a day. Straight-line interpolation would erase their daily cycle. No imputed hours fall in the test period |
| Target | `Global_active_power`, kW | As specified |
| Horizon | 24 h, issued at midnight | Day-ahead planning |
| Test | Last 14 complete days, rolling origins, no refitting of parameters | One 24 h forecast is too noisy to rank models; 14 origins give 336 errors and allow a DM test |
| Metrics | MAE, RMSE, MASE, Bias, interval coverage, DM test | Absolute, squared and scaled errors, plus significance |
| SARIMA | AIC grid over p, q = 0–6 and d = 0–2 (147 fits), then a seasonal (P, Q) check; 8-week estimation window | As required. AIC is compared only within the same d |
| XGBoost | Direct multi-horizon model: one row per (origin, step), with all features taken from before the origin; feature set chosen on a 28-day validation block | Using `lag_1` with real test values would turn the task into 1-hour-ahead forecasting, which is leakage |
| Chronos-2 | Zero-shot with an 8-week context, all 14 origins in one batch; a variant with known-future calendar covariates | Fair comparison with SARIMA, which uses the same window |

## Data leakage and forecast realism

- Calendar features (hour, weekday, month) are known in advance, so they are safe.
- Lagged target values and measured variables observed **before** the origin are safe. That includes values from 24 h earlier, for every step of a 24 h forecast.
- Realised future `Global_reactive_power`, `Voltage` and `Global_intensity` are **not** known at the origin. Models that use them (`*_conditional`) produce *conditional* forecasts and are not counted as forecasting models.
- No scaling is fitted on the full dataset. Model selection uses AIC or a validation block, never the test set.

## Tests

`pytest` checks the following:

- metric definitions (MASE = 0 for a perfect forecast, and MASE = 1 for the in-sample seasonal naive forecast)
- benchmark lengths and values
- no look-ahead in the features: changing the target after the origin leaves every feature row unchanged
- gap filling
- the train/test split
