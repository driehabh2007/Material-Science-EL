"""Nested group-aware XGBoost tuning for an exploratory model comparison.

Run from the project root with: python src/tune_grouped.py
Outer folds estimate the tuning procedure; inner folds choose hyperparameters.
The current groups are powder-size blocks, not verified publication IDs.
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, RandomizedSearchCV
from xgboost import XGBRegressor
from prep import load, PHYS, ROOT
from models import xgb


def metrics(y_true, prediction):
    return {
        "R2": float(r2_score(y_true, prediction)),
        "RMSE": float(mean_squared_error(y_true, prediction) ** 0.5),
        "MAE": float(mean_absolute_error(y_true, prediction)),
    }


d = load()
X = d[PHYS]
y = d.RD_pct.to_numpy()
groups = d.study_block.to_numpy()
unique_groups = np.unique(groups)
if len(unique_groups) < 3:
    raise ValueError("Nested group tuning needs at least three distinct groups.")

default_oof = np.full(len(d), np.nan)
tuned_oof = np.full(len(d), np.nan)
best_params_by_block = []
parameter_space = {
    "n_estimators": [150, 300, 500, 700],
    "max_depth": [1, 2, 3, 4],
    "learning_rate": [0.01, 0.03, 0.06],
    "min_child_weight": [1, 3, 5],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_lambda": [1.0, 5.0, 10.0],
}

outer = LeaveOneGroupOut()
for fold, (train_idx, test_idx) in enumerate(outer.split(X, y, groups), start=1):
    # Baseline: the current hand-set XGBoost configuration.
    baseline = xgb().fit(X.iloc[train_idx], y[train_idx])
    default_oof[test_idx] = baseline.predict(X.iloc[test_idx])

    train_groups = groups[train_idx]
    inner_splits = min(4, len(np.unique(train_groups)))
    inner = GroupKFold(n_splits=inner_splits)
    search = RandomizedSearchCV(
        estimator=XGBRegressor(
            objective="reg:squarederror", random_state=0, n_jobs=1
        ),
        param_distributions=parameter_space,
        n_iter=16,
        scoring="neg_mean_absolute_error",
        cv=inner,
        refit=True,
        random_state=fold,
        n_jobs=1,
    )
    search.fit(X.iloc[train_idx], y[train_idx], groups=train_groups)
    tuned_oof[test_idx] = search.predict(X.iloc[test_idx])
    best_params_by_block.append({
        "held_out_block_proxy": int(groups[test_idx][0]),
        "best_params": search.best_params_,
    })
    print(f"outer fold {fold}/{len(unique_groups)} complete", flush=True)

if np.isnan(default_oof).any() or np.isnan(tuned_oof).any():
    raise RuntimeError("Nested group evaluation did not generate a prediction for every row.")

predictions = pd.DataFrame({
    "y": y,
    "study_block": groups,
    "default_prediction": default_oof,
    "tuned_prediction": tuned_oof,
})
predictions["default_residual"] = predictions.y - predictions.default_prediction
predictions["tuned_residual"] = predictions.y - predictions.tuned_prediction
predictions.to_csv(ROOT / "results" / "tuned_oof_predictions_unseen_block.csv", index=False)

comparison = pd.DataFrame([
    {"model": "XGBoost defaults", **metrics(y, default_oof)},
    {"model": "XGBoost nested group tuning", **metrics(y, tuned_oof)},
])
comparison.to_csv(ROOT / "results" / "tuned_model_comparison.csv", index=False)
with open(ROOT / "results" / "tuned_best_params_by_block.json", "w", encoding="utf-8") as f:
    json.dump(best_params_by_block, f, indent=2)

print(comparison.round(3).to_string(index=False))
print("Groups are contiguous powder-size blocks, not verified paper IDs.")
