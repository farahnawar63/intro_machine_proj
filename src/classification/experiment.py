"""Classification experiment helpers (owner: Habiba).

Same idea as the team's src/tuning/search.py (which is built for regression):
one fixed 5-fold CV, the same metrics for every model, and one results CSV.

    from src.classification.experiment import baseline, log_result
    row = baseline("random_forest", build_model, X_train, y_train, n_test=len(X_test))
    log_result(row)
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

SEED = 42

# 5-fold CV, stratified so every fold keeps the ~30% cancellation rate,
# shuffled with a fixed seed so every model sees exactly the same folds.
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}

ROOT = Path(__file__).resolve().parents[2]
RESULTS_CSV = ROOT / "outputs" / "results_classification.csv"

# Same columns as the existing outputs/results_classification.csv
COLUMNS = [
    "model", "stage", "params",
    "cv_accuracy", "cv_precision", "cv_recall", "cv_f1", "cv_roc_auc",
    "fit_seconds", "cv_seconds", "n_train", "n_test_held_out",
]


def cv_scores(pipe, X, y) -> dict:
    """Run 5-fold CV on TRAIN data only and return the mean of every metric."""
    t0 = time.perf_counter()
    # n_jobs=1 here because the models themselves already use all CPU cores
    cv = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, n_jobs=1)
    scores = {f"cv_{m}": round(cv[f"test_{m}"].mean(), 4) for m in SCORING}
    scores["fit_seconds"] = round(cv["fit_time"].mean(), 2)
    scores["cv_seconds"] = round(time.perf_counter() - t0, 2)
    return scores


def baseline(name, build_model, X, y, n_test=None) -> dict:
    """Untuned model (library defaults) evaluated with 5-fold CV. Never uses the test set."""
    row = {"model": name, "stage": "baseline", "params": "defaults"}
    row.update(cv_scores(build_model(), X, y))
    row.update({"n_train": len(X), "n_test_held_out": n_test})
    return row


def log_result(row: dict, path: Path = RESULTS_CSV) -> pd.DataFrame:
    """Write the row to the results CSV.

    If the same model + stage is already there it is replaced, so running
    the experiment again does not create duplicate rows.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([{c: row.get(c) for c in COLUMNS}])
    if path.exists():
        old = pd.read_csv(path)
        same = (old["model"] == row["model"]) & (old["stage"] == row["stage"])
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new
