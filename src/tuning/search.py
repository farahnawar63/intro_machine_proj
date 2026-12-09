"""Shared tuning helper: RandomizedSearchCV, 5-fold CV, RMSE, logged to the results CSV.

Usage:
    from src.tuning.search import tune(hyperparameter tuning or optimal setting), log_result
    res = tune("xgboost", XGBRegressor(random_state=42),
               {"n_estimators": randint(200, 800), "max_depth": randint(3, 10)},
               X_train, y_train)
    log_result(res)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate

from src.preprocessing.regression_pipeline import build_regression_pipeline

# Global configuration and experiment set up: 

# Keep seed (starting number) fixed at 42 so all of our tuning runs are fully reproducible (and not random)
SEED = 42

# 5-fold Cross-Validation (shuffled to prevent ordering bias = prevent that the bias creats an AI pattern)
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)

# Scoring dictionary: scikit-learn uses negative values for errors (maximize utility),
# so we use neg_root_mean_squared_error and neg_mean_absolute_error.
SCORING = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2"
}

# Where we log performance across different models
RESULTS_CSV = Path("outputs/results_regression.csv")
COLUMNS = [
    "model", "stage", "best_params", "search_space",
    "cv_rmse", "cv_rmse_std", "cv_mae", "cv_r2",
    "test_rmse", "test_mae", "test_r2", "train_time_s"
]


def _prefix(params: dict, log_target: bool) -> dict:
    """Helper to prefix param names so RandomizedSearchCV knows they belong to the model.
    
    Why this is needed:
    Our pipeline wraps the model inside TransformedTargetRegressor if log_target=True,
    or directly inside the pipeline step otherwise.
    - If log_target=True: parameter goes to 'model__regressor__<param>'
    - If log_target=False: parameter goes to 'model__<param>'
    """
    p = "model__regressor__" if log_target else "model__"
    return {p + k: v for k, v in params.items()}


def _unprefix(params: dict) -> dict:
    """Strip the 'model__regressor__' or 'model__' prefix back off.
    
    Cleans up the best_params dictionary so we can save and read normal param names
    like {'max_depth': 6} instead of {'model__regressor__max_depth': 6}.
    """
    return {k.split("__")[-1]: v for k, v in params.items()}


def _describe(space: dict) -> dict:
    """Convert search space distributions into a human-readable JSON-friendly dictionary.
    
    If it's a scipy distribution (like randint/uniform), extract the name and rounded args
    (e.g., 'randint(200, 800)'). If it's a list/range, just keep it as a list.
    """
    out = {}
    for k, v in space.items():
        if hasattr(v, "dist"):  # Check if it's a scipy.stats frozen distribution
            out[k] = f"{v.dist.name}{tuple(round(a, 6) for a in v.args)}"
        else:
            out[k] = list(v)
    return out


def baseline(name, estimator, X, y, scale=True, log_target=True) -> dict:
    
    """Evaluate untuned model performance using 5-fold CV on TRAIN data only.
    
    Gives us a starting benchmark before doing any hyperparameter tuning.
    Never show this function test data!
    """
    # 1. Build the preprocessing + model pipeline
    pipe = build_regression_pipeline(estimator, scale=scale, log_target=log_target)
    
    # 2. Time and run 5-fold cross-validation in parallel (-1 jobs) to train multiple (n) models simultaneously across n-cores (CPUs)
    t0 = time.perf_counter()
    cv = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, n_jobs=-1)
    elapsed = round(time.perf_counter() - t0, 1)
    
    # 3. Format results (flip negative sign back to positive for RMSE and MAE)
    return {
        "model": name,
        "stage": "baseline",
        "best_params": "{}",  # No tuning params for baseline
        "search_space": "",
        "cv_rmse": -cv["test_rmse"].mean(),
        "cv_rmse_std": cv["test_rmse"].std(),
        "cv_mae": -cv["test_mae"].mean(),
        "cv_r2": cv["test_r2"].mean(),
        "train_time_s": elapsed
    }


def tune(name, estimator, space, X, y, n_iter=30, scale=True, log_target=True):
    """Run RandomizedSearchCV over the specified search space using 5-fold CV.
    
    Refits the best estimator on the ENTIRE training set using RMSE.
    Returns:
        (row_dict, fitted_best_pipeline)
    
    CRITICAL: Keep test data completely out of here to avoid data leakage!
    """
    # 1. Set up pipeline and prefix search space keys for sklearn compatibility
    pipe = build_regression_pipeline(estimator, scale=scale, log_target=log_target)
    prefixed_space = _prefix(space, log_target)
    
    # 2. Configure random search (refit="rmse" to pick best model by RMSE)
    search = RandomizedSearchCV(
        pipe,
        prefixed_space,
        n_iter=n_iter,
        scoring=SCORING,
        refit="rmse",
        cv=CV,
        random_state=SEED,
        n_jobs=-1,
        verbose=1
    )
    
    # 3. Fit search across all folds + refit best model on full training set
    t0 = time.perf_counter()
    search.fit(X, y)
    elapsed = round(time.perf_counter() - t0, 1)
    
    # 4. Extract scores corresponding to the winning set of parameters
    i = search.best_index_
    r = search.cv_results_
    
    # Pack up the results (again, convert negative sklearn errors to positive metrics)
    row = {
        "model": name,
        "stage": "tuned",
        "best_params": json.dumps(_unprefix(search.best_params_), default=str),
        "search_space": json.dumps(_describe(space)),
        "cv_rmse": -r["mean_test_rmse"][i],
        "cv_rmse_std": r["std_test_rmse"][i],
        "cv_mae": -r["mean_test_mae"][i],
        "cv_r2": r["mean_test_r2"][i],
        "train_time_s": elapsed
    }
    
    return row, search.best_estimator_


def log_result(row: dict, path: Path = RESULTS_CSV) -> None:
    """Appends results to the shared CSV file.
    
    Creates outputs/ directory if it doesn't exist yet.
    Fills test_rmse, test_mae, and test_r2 with NaN for now—
    these will be evaluated on the holdout test set in step A8!
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Ensure DataFrame columns match our schema exactly
    df = pd.DataFrame([{c: row.get(c, np.nan) for c in COLUMNS}])
    
    # Append mode ("a") is used to write header only if the file is brand new
    df.to_csv(path, mode="a", header=not path.exists(), index=False)