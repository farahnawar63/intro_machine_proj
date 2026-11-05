# -*- coding: utf-8 -*-
"""Baseline Ridge Regression Model for ADR Prediction (Pair 1).

Uses shared deterministic cleaning (src/preprocessing/clean.py) and the leakage-safe
regression pipeline (src/preprocessing/regression_pipeline.py) with TransformedTargetRegressor
(log1p target transformation) and 5-fold cross-validation on the 80% training split (seed=42),
keeping the 20% test split untouched for Milestone 2 final evaluation.
"""
from __future__ import annotations

from pathlib import Path
import time

# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split

from src.preprocessing.clean import clean_data, regression_rows
from src.preprocessing.regression_pipeline import build_regression_pipeline, split_xy


def run_ridge_baseline(
    data_path: str | Path = "data/H2.csv",
    results_path: str | Path = "outputs/results_regression.csv",
    seed: int = 42,
) -> dict:
    df = pd.read_csv(data_path)

    # 1. Deterministic shared cleaning + regression row filtering (ADR > 0, ADR <= 1000)
    cleaned_df, cleaning_log = clean_data(df)
    reg_df, cleaning_log = regression_rows(cleaned_df, cleaning_log)

    # 2. Split features (X) and target (y)
    X, y = split_xy(reg_df)
    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    # 3. 80/20 Train/Test split (seed=42) — test set held out untouched
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed
    )

    # 4. Build Ridge Regression pipeline (with StandardScaler and log1p(ADR) target transform)
    ridge = build_regression_pipeline(Ridge(alpha=1.0), scale=True)

    # 5. Evaluate with 5-Fold Cross-Validation on the training split
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    t0 = time.perf_counter()
    cv_scores = cross_validate(
        ridge,
        X_train,
        y_train,
        cv=cv,
        scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"),
        n_jobs=-1,
    )
    cv_seconds = time.perf_counter() - t0

    cv_mae = float(-np.mean(cv_scores["test_neg_mean_absolute_error"]))
    cv_rmse = float(-np.mean(cv_scores["test_neg_root_mean_squared_error"]))
    cv_r2 = float(np.mean(cv_scores["test_r2"]))

    # 6. Also fit on the training split to report training fit metrics
    t1 = time.perf_counter()
    ridge.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t1
    y_pred_train = ridge.predict(X_train)
    train_mae = float(mean_absolute_error(y_train, y_pred_train))
    train_rmse = float(np.sqrt(mean_squared_error(y_train, y_pred_train)))
    train_r2 = float(r2_score(y_train, y_pred_train))

    results_row = {
        "model": "ridge",
        "stage": "baseline",
        "params": '{"alpha": 1.0, "scale": true, "log_target": true}',
        "cv_mae": round(cv_mae, 4),
        "cv_rmse": round(cv_rmse, 4),
        "cv_r2": round(cv_r2, 4),
        "train_mae": round(train_mae, 4),
        "train_rmse": round(train_rmse, 4),
        "train_r2": round(train_r2, 4),
        "fit_seconds": round(fit_seconds, 4),
        "cv_seconds": round(cv_seconds, 4),
        "n_train": int(len(X_train)),
        "n_test_held_out": int(len(X_test)),
    }

    out_path = Path(results_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([results_row]).to_csv(out_path, index=False)

    print("Ridge Regression Baseline (5-Fold CV on 80% Train Split)")
    print(f"  CV MAE:  {cv_mae:.4f}")
    print(f"  CV RMSE: {cv_rmse:.4f}")
    print(f"  CV R2:   {cv_r2:.4f}")
    print(f"  Saved to {out_path}")
    return results_row


if __name__ == "__main__":
    run_ridge_baseline()
