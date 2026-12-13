"""XGBoost baseline: default settings, 5-fold CV on TRAIN data only.

This is the "before" row for XGBoost. 
Run from the repo root:
    python -m src.regression.xgboost_model
"""
import time

import pandas as pd
from xgboost import XGBRegressor

from src.preprocessing.regression_pipeline import build_regression_pipeline

# Reuse data prep, CV and evaluation so XGBoost gets the exact same
# cleaning, 80/20 split (seed 42) and 5 folds as Ridge and Random Forest
# -> the comparison between the 3 models is fair
from src.regression.regression_models import (SEED, RESULTS_PATH, prepare_data,
                                              evaluate_cv_model)


def build_xgb_baseline():
    """Build the untuned XGBoost pipeline (preprocessing + model).
    """
    # Why these settings:
    # 1. Library defaults only: no tuning, otherwise it isn't a real baseline.
    #    (tree_method="hist": groups feature values into bins before splitting, 
    #    so training is much faster on ~40k rows).
    # 2. scale=False: trees split on thresholds (e.g. LeadTime > 30), so scaling
    #    the numbers doesn't change the splits at all.
    # 3. log_target=True: ADR is right-skewed, and Ridge/RF also use log1p(ADR),
    #    so all 3 models predict the target the same way.
    model = XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist")
    return build_regression_pipeline(model, scale=False, log_target=True)


def run_xgb_baseline():
    """Evaluate the XGBoost baseline with 5-fold CV and append the row to the results CSV.

    CRITICAL: the test set is returned by prepare_data() but never used here.
    It is only touched once, at the end, in A8.
    """
    # 1. Load, clean and split the data (same split as data prep's models)
    X_train, _X_test, y_train, _y_test, cv = prepare_data()

    # 2. Time and run 5-fold CV on train only
    #    (whole pipeline inside CV -> encoders are refit per fold, no leakage)
    t0 = time.perf_counter()
    row = evaluate_cv_model("XGBoost", build_xgb_baseline(), X_train, y_train, cv)
    row["Stage"] = "Baseline"
    print(f"XGBoost baseline CV done in {time.perf_counter() - t0:.1f}s")

    # 3. Keep the same columns as other models's rows so all models sit in one table
    df = pd.DataFrame([row])[["Model", "MAE", "MSE", "RMSE", "R2", "Stage"]]

    # 4. Append mode ("a") adds the row without deleting Ridge/RF results;
    #    the header is written only if the file is brand new
    df.to_csv(RESULTS_PATH, mode="a", header=not RESULTS_PATH.exists(), index=False)

    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run_xgb_baseline()