"""Shared tuning helper: 5-fold CV, RMSE, logged to the results CSV.

Three tuning methods are available (all use the same CV + metric so results are comparable):
    - GridSearchCV          -> used for Ridge (tries every combination)
    - tune()                -> RandomizedSearchCV (samples random combinations)
    - tune_optuna()         -> Optuna TPE / Bayesian search (learns from past trials)

Usage:
    from scipy.stats import randint
    from src.tuning.search import tune, tune_optuna, log_result

    # Random search
    row, best = tune("xgboost", XGBRegressor(random_state=42),
                     {"n_estimators": randint(200, 800), "max_depth": randint(3, 10)},
                     X_train, y_train, scale=False)
    log_result(row)

    # Optuna search
    def space(trial):
        return {"max_depth": trial.suggest_int("max_depth", 3, 10)}
    row, best, study = tune_optuna("xgboost", XGBRegressor(random_state=42),
                                   space, X_train, y_train, scale=False)
    log_result(row)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import ( KFold, GridSearchCV, RandomizedSearchCV,cross_val_score, cross_validate)

from src.preprocessing.regression_pipeline import build_regression_pipeline

# Global configuration and experiment set up:

# Keep seed fixed at 42 so every "random" choice (fold shuffling, sampled params,
# Optuna trials) is the same on every run -> results are fully reproducible
SEED = 42

# 5-fold Cross-Validation. Shuffled because H2.csv is ordered by arrival date:
# without shuffling, each fold would contain only certain months/seasons
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)

# Scoring dictionary: scikit-learn always maximizes a score, so errors are given
# as negatives (neg_root_mean_squared_error, neg_mean_absolute_error).
# We flip the sign back later to report normal positive errors.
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
    """Helper to prefix param names so the search knows they belong to the model.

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
        if hasattr(v, "dist"):  # Check if it's a scipy.stats frozen distribution (locked in parameters)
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
    # (whole pipeline goes into CV, so encoders/scalers are refit inside each fold -> no leakage)
    pipe = build_regression_pipeline(estimator, scale=scale, log_target=log_target)

    # 2. Time and run 5-fold cross-validation in parallel 
    # (n_jobs=-1 = use all CPU cores, so several folds train at the same time)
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

    Random search: instead of trying EVERY combination (grid search), it samples
    n_iter random combinations -> much faster, and usually gets close to the best.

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

def tune_grid(name, estimator, param_grid, X, y,
              scale=True, log_target=True):
    """
    Run GridSearchCV using 5-fold cross-validation.

    Tests every combination in the parameter grid.
    Selects the best model using RMSE.

    Args:
        name: Model name.
        estimator: Machine learning model.
        param_grid: Parameters to test.
        X: Training features.
        y: Training target.

    Returns:
        Results dictionary and fitted best pipeline.
    """

    # 1. Build preprocessing and model pipeline
    pipe = build_regression_pipeline(
        estimator,
        scale=scale,
        log_target=log_target
    )

    # 2. Add pipeline prefixes to parameter names
    prefixed_grid = _prefix(param_grid, log_target)

    # 3. Configure GridSearchCV
    search = GridSearchCV(
        estimator=pipe,
        param_grid=prefixed_grid,
        scoring=SCORING,
        refit="rmse",
        cv=CV,
        n_jobs=-1,
        verbose=1
    )

    # 4. Run the search
    t0 = time.perf_counter()
    search.fit(X, y)
    elapsed = round(time.perf_counter() - t0, 1)

    # 5. Get the best combination's CV results
    i = search.best_index_
    r = search.cv_results_

    # 6. Prepare results for the CSV
    row = {
        "model": name,
        "stage": "tuned",
        "best_params": json.dumps(
            _unprefix(search.best_params_),
            default=str
        ),
        "search_space": json.dumps(_describe(param_grid)),
        "cv_rmse": -r["mean_test_rmse"][i],
        "cv_rmse_std": r["std_test_rmse"][i],
        "cv_mae": -r["mean_test_mae"][i],
        "cv_r2": r["mean_test_r2"][i],
        "train_time_s": elapsed
    }

    # 7. Return results and fitted best model
    return row, search.best_estimator_


def tune_optuna(name, estimator, space_fn, X, y, n_trials=40, scale=True, log_target=True,
                space_desc: dict | None = None):
    """Run an Optuna (TPE / Bayesian) search using the same 5-fold CV and RMSE.

    How it differs from random search:
    Random search picks every combination blindly. Optuna's TPE sampler looks at the
    trials it already ran, models which values gave low RMSE, and samples more from
    that "good" region -> usually finds a good setting in fewer trials.

    space_fn(trial) must return a dict of plain param names, e.g.
        {"max_depth": trial.suggest_int("max_depth", 3, 10)}
    space_desc is an optional readable copy of the search space for the CSV/report.

    Returns:
        (row_dict, fitted_best_pipeline, study)

    CRITICAL: Keep test data completely out of here to avoid data leakage!
    """
    # 1. Objective = what Optuna calls once per trial. It returns the number to minimize.
    def objective(trial):
        # Build a fresh pipeline and plug in this trial's param values
        pipe = build_regression_pipeline(estimator, scale=scale, log_target=log_target)
        pipe.set_params(**_prefix(space_fn(trial), log_target))

        # Score with the SAME 5 folds as baseline() and tune() -> fair comparison
        rmse = -cross_val_score(pipe, X, y, cv=CV, n_jobs=-1,
                                scoring="neg_root_mean_squared_error")
        return rmse.mean()

    # 2. Create the study (direction="minimize" since lower RMSE is better).
    #    Seeded sampler so the same trials are picked on every run.
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED)
    )

    # 3. Run all trials and time the whole search
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    # 4. Optuna only tracked RMSE, so re-run CV once on the best params to get MAE and R² too
    best = build_regression_pipeline(estimator, scale=scale, log_target=log_target)
    best.set_params(**_prefix(study.best_params, log_target))
    cv = cross_validate(best, X, y, cv=CV, scoring=SCORING, n_jobs=-1)

    # 5. Refit the best pipeline on the ENTIRE training set (this is what gets saved later)
    best.fit(X, y)
    elapsed = round(time.perf_counter() - t0, 1)

    # Pack up the results in the same format as tune()
    row = {
        "model": name,
        "stage": "tuned",
        "best_params": json.dumps(study.best_params, default=str),
        "search_space": json.dumps(space_desc) if space_desc else "",
        "cv_rmse": -cv["test_rmse"].mean(),
        "cv_rmse_std": cv["test_rmse"].std(),
        "cv_mae": -cv["test_mae"].mean(),
        "cv_r2": cv["test_r2"].mean(),
        "train_time_s": elapsed
    }

    return row, best, study


def log_result(row: dict, path: Path = RESULTS_CSV) -> None:
    """Appends results to the shared CSV file.

    Creates outputs/ directory if it doesn't exist yet.
    Fills test_rmse, test_mae, and test_r2 with NaN for now:
    these will be evaluated on the holdout test set in step A8!
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # Ensure DataFrame columns match our schema exactly
    df = pd.DataFrame([{c: row.get(c, np.nan) for c in COLUMNS}])

    # Append mode ("a") adds a new row without deleting old ones;
    # the header is written only if the file is brand new
    df.to_csv(path, mode="a", header=not path.exists(), index=False)