"""Does the AIC-preferred seasonal order also forecast better?

Compares the test accuracy of SARIMA(p,d,q) with the AIC-preferred seasonal
part (1,1,1)24 against the simpler (0,1,1)24 used during the grid search.
Writes outputs/metrics/sarima_seasonal_sensitivity.csv (quoted in the report, Q2).

Usage:  python scripts/sarima_seasonal_sensitivity.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config as C  # noqa: E402
from household_power import data as D  # noqa: E402
from household_power import evaluation as E  # noqa: E402
from household_power.models import sarimax as S  # noqa: E402

if __name__ == "__main__":
    y = D.load_hourly().loc[: C.TEST_END][C.TARGET]
    train, test = D.train_test_split(y)
    origins = D.forecast_origins(test.index)
    window = train.iloc[-C.SARIMA_TRAIN_WEEKS * C.WEEKLY_PERIOD:]
    order = S.select_order(pd.read_csv(C.METRICS_DIR / "sarima_grid_search.csv"), d=0)

    rows = []
    for seasonal in [(0, 1, 1, 24), (1, 1, 1, 24)]:
        res = S.fit_sarimax(window, order, seasonal_order=seasonal)
        fc = S.rolling_forecasts(res, y, origins, window_start=window.index[0])
        row = E.evaluate(f"SARIMA{order}x{seasonal}", test, fc["forecast"].clip(lower=0), train)
        row.update({"aic": res.aic, "bic": res.bic,
                    "coverage80": E.coverage(test, fc["lo80"], fc["hi80"])})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(C.METRICS_DIR / "sarima_seasonal_sensitivity.csv", index=False)
    print(out.round(4).to_string())
