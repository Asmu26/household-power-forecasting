"""XGBoost direct multi-horizon model with a feature-group ablation.

Model selection happens on a validation block (the last 4 weeks of the
training period), never on the test set: the number of boosting rounds is
chosen by early stopping on that block, and the feature set reported as the
main "xgboost" model is the true-forecast feature set with the lowest
validation RMSE. The model is then refitted on all training data.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import xgboost as xgb

from .. import config as C
from .. import features as F

VALIDATION_DAYS = 28
# Training rows use forecast origins every ORIGIN_STRIDE hours (00:00, 04:00, ...).
# Neighbouring origins produce almost identical rows, so this cuts the table
# (and fitting time) by 4x with negligible loss of information.
ORIGIN_STRIDE = 4

PARAMS = dict(
    n_estimators=2000,
    learning_rate=0.05,
    max_depth=6,
    min_child_weight=10,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="reg:squarederror",
    tree_method="hist",
    random_state=C.RANDOM_STATE,
    n_jobs=2,
)

# Feature sets for the ablation (cumulative), plus the conditional/oracle set
FEATURE_SETS = {
    "calendar": ["calendar"],
    "+lags": ["calendar", "lags"],
    "+rolling": ["calendar", "lags", "rolling"],
    "+measured": ["calendar", "lags", "rolling", "measured"],
    "+submeter": ["calendar", "lags", "rolling", "measured", "submeter"],
    "conditional (+future measured)": ["calendar", "lags", "rolling", "measured", "conditional"],
}


def split_rows(table: pd.DataFrame, test_start: pd.Timestamp, test_origins):
    """Training rows: target hour before the test period.
    Test rows: the 24 steps from each midnight test origin."""
    train = table[(table.index < test_start) & (table["origin"].dt.hour % ORIGIN_STRIDE == 0)]
    test = table[table["origin"].isin(test_origins)]
    return train, test.sort_index()


def fit_xgb(train: pd.DataFrame, cols: list[str]) -> tuple[xgb.XGBRegressor, int, float]:
    """Early-stop on the last VALIDATION_DAYS, then refit on everything."""
    cut = train.index.max() - pd.Timedelta(days=VALIDATION_DAYS)
    tr, va = train[train.index <= cut], train[train.index > cut]
    # Validation rows must be genuine forecasts from origins after the cut
    va = va[va["origin"] > cut]
    model = xgb.XGBRegressor(**PARAMS, early_stopping_rounds=100)
    model.fit(tr[cols], tr["target"], eval_set=[(va[cols], va["target"])], verbose=False)
    best_iter = model.best_iteration + 1
    val_rmse = float(np.sqrt(np.mean((model.predict(va[cols]) - va["target"]) ** 2)))

    final = xgb.XGBRegressor(**{**PARAMS, "n_estimators": best_iter})
    final.fit(train[cols], train["target"], verbose=False)
    return final, best_iter, val_rmse


def run_ablation(hourly: pd.DataFrame, test_start, test_origins) -> dict:
    """Fit one model per feature set; return predictions, scores and models."""
    table = F.build_supervised(hourly)
    train, test = split_rows(table, test_start, test_origins)
    results, preds, models = [], {}, {}
    for name, groups in FEATURE_SETS.items():
        cols = F.columns_for(groups)(table)
        t0 = time.time()
        model, n_iter, val_rmse = fit_xgb(train, cols)
        p = pd.Series(np.clip(model.predict(test[cols]), 0, None), index=test.index)
        preds[name] = p
        models[name] = (model, cols)
        results.append({"feature_set": name, "n_features": len(cols), "boosting_rounds": n_iter,
                        "validation_RMSE": val_rmse,
                        "test_RMSE": float(np.sqrt(np.mean((p - test["target"]) ** 2))),
                        "test_MAE": float(np.mean(np.abs(p - test["target"]))),
                        "fit_seconds": time.time() - t0,
                        "true_forecast": "conditional" not in groups})
    scores = pd.DataFrame(results)
    true_sets = scores[scores.true_forecast]
    best = true_sets.sort_values("validation_RMSE").iloc[0]["feature_set"]
    return {"scores": scores, "preds": preds, "models": models, "best_set": best,
            "train": train, "test": test}


def group_importance(model: xgb.XGBRegressor, cols: list[str]) -> pd.DataFrame:
    """Total gain per feature and per feature group."""
    gain = model.get_booster().get_score(importance_type="total_gain")
    imp = pd.DataFrame({"feature": cols, "gain": [gain.get(c, 0.0) for c in cols]})
    imp["share"] = imp["gain"] / imp["gain"].sum()
    imp["group"] = imp["feature"].map(F.feature_group)
    return imp.sort_values("share", ascending=False)


def permutation_group_importance(model, cols, test: pd.DataFrame, n_repeats: int = 5) -> pd.DataFrame:
    """Increase in test RMSE when all features of one group are shuffled together.
    Shuffling whole groups avoids under-crediting groups of correlated features."""
    rng = np.random.default_rng(C.RANDOM_STATE)
    base = np.sqrt(np.mean((model.predict(test[cols]) - test["target"]) ** 2))
    rows = []
    for g in sorted({F.feature_group(c) for c in cols}):
        gcols = [c for c in cols if F.feature_group(c) == g]
        incs = []
        for _ in range(n_repeats):
            X = test[cols].copy()
            perm = rng.permutation(len(X))
            X[gcols] = X[gcols].to_numpy()[perm]
            incs.append(np.sqrt(np.mean((model.predict(X) - test["target"]) ** 2)) - base)
        rows.append({"group": g, "n_features": len(gcols), "RMSE_increase": float(np.mean(incs)),
                     "RMSE_increase_sd": float(np.std(incs))})
    return pd.DataFrame(rows).sort_values("RMSE_increase", ascending=False)
