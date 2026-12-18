"""Classification experiment helpers (part: Habiba).

One fixed 5-fold CV, the same metrics for every model, and one results CSV,
so all the classification models are compared in the same way
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import optuna
import pandas as pd
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import StratifiedKFold, cross_validate

SEED = 42
optuna.logging.set_verbosity(optuna.logging.WARNING)   # keep only the progress bar

# 5 folds, stratified -> every fold keeps the ~30% cancellation rate
# shuffle + fixed seed -> every model is tested on exactly the same folds (fair comparison)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# The metrics we calculate for every model (class 1 = canceled)
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "f1_not_canceled": make_scorer(f1_score, pos_label=0),   # F1 of class 0 (not canceled)
    "roc_auc": "roc_auc",
}

ROOT = Path(__file__).resolve().parents[2]
RESULTS_CSV = ROOT / "outputs" / "results_classification.csv"
TUNING_DIR = ROOT / "outputs" / "classification"   # best params + every Optuna trial

# Optuna maximizes F1: accuracy is misleading with a 70/30 class split
TUNING_METRIC = "f1"

COLUMNS = [
    "model", "stage", "params",
    "cv_accuracy", "cv_precision", "cv_recall", "cv_f1", "cv_f1_not_canceled", "cv_roc_auc",
    "fit_seconds", "cv_seconds", "n_train", "n_test_held_out",
]


def cv_scores(pipe, X, y) -> dict:
    """Run 5-fold CV on TRAIN data only and return the mean of every metric"""
    t0 = time.perf_counter()
    # The whole pipeline (preprocessing + model) is refitted on every training fold -> no leakage
    cv = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, n_jobs=1)
    scores = {f"cv_{m}": round(cv[f"test_{m}"].mean(), 4) for m in SCORING}
    scores["fit_seconds"] = round(cv["fit_time"].mean(), 2)
    scores["cv_seconds"] = round(time.perf_counter() - t0, 2)
    return scores


def baseline(name, build_model, X, y, n_test=None) -> dict:
    """Untuned model (library defaults) evaluated with 5-fold CV. Never uses the test set."""
    row = {"model": name, "stage": "baseline", "params": "defaults"}
    row.update(cv_scores(build_model(), X, y))  # build_model() with no params = defaults
    row.update({"n_train": len(X), "n_test_held_out": n_test})  # test size only recorded, not used
    return row


def tune_optuna(name, build_model, space_fn, X, y, n_trials=30, metric=TUNING_METRIC,
                n_test=None, space_desc=None):
    """Optuna search with the same 5 folds as baseline() , Never uses the test set
    Returns (row_for_results_csv, study)
    """
    # One trial: pick hyperparameters > build the pipeline > mean CV F1
    def objective(trial):
        pipe = build_model(space_fn(trial))
        cv = cross_validate(pipe, X, y, cv=CV, scoring=SCORING[metric], n_jobs=1)
        return cv["test_score"].mean()

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    search_seconds = round(time.perf_counter() - t0, 1)

    # During the search we only calculated F1 (faster)
    best = study.best_params
    row = {"model": name, "stage": "tuned", "params": json.dumps(best, default=str)}
    row.update(cv_scores(build_model(best), X, y))
    row.update({"n_train": len(X), "n_test_held_out": n_test})

    # Save the search details
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    with open(TUNING_DIR / f"{name}_tuning.json", "w", encoding="utf-8") as fh:
        json.dump({"model": name, "optimizer": "Optuna TPESampler(seed=42)",
                   "metric": f"cv_{metric} (5-fold stratified, train only)",
                   "n_trials": n_trials, "search_seconds": search_seconds,
                   "search_space": space_desc, "best_params": best,
                   "best_cv_score": round(study.best_value, 4)},
                  fh, indent=2, default=str)
    study.trials_dataframe().to_csv(TUNING_DIR / f"{name}_optuna_trials.csv", index=False)
    return row, study


def rescore(name, build_model, X, y, n_test=None) -> dict:
    """Re-run CV for an already tuned model with its saved best params (no new tuning)
    Used to fill new metric columns without repeating the Optuna search
    """
    with open(TUNING_DIR / f"{name}_tuning.json", encoding="utf-8") as fh:
        best = json.load(fh)["best_params"]
    row = {"model": name, "stage": "tuned", "params": json.dumps(best, default=str)}
    row.update(cv_scores(build_model(best), X, y))
    row.update({"n_train": len(X), "n_test_held_out": n_test})
    return row


def log_result(row: dict, path: Path = RESULTS_CSV) -> pd.DataFrame:
    """Write the row to the results CSV
    If the same model + stage is already there it is replaced, so running
    the experiment again does not create duplicate rows
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([{c: row.get(c) for c in COLUMNS}])
    if path.exists():
        old = pd.read_csv(path)
        same = (old["model"] == row["model"]) & (old["stage"] == row["stage"])
        new = pd.concat([old[~same], new], ignore_index=True)[COLUMNS]
    new.to_csv(path, index=False)
    return new
