"""Final model selection, ONE test-set evaluation, and saving the deployed pipeline (owner: Habiba).

    from src.classification.select_and_save import select_best, final_test
    choice = select_best(n_train=len(X_train))      # uses CV results only
    report = final_test(choice, X_train, y_train, X_test, y_test)

Selection rule (CV only, the test set is not looked at):
    1. Highest cross-validated F1 among the tuned models.
    2. Models within TIE_MARGIN of the best F1 are treated as tied
       (the difference is smaller than normal fold-to-fold variation);
       the tie is broken by the higher cross-validated ROC-AUC.

The test set is used exactly once, in final_test(), on the selected model.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src.classification.experiment import RESULTS_CSV, ROOT

TIE_MARGIN = 0.005
OUT_DIR = ROOT / "outputs" / "classification"
ARTIFACT = ROOT / "artifacts" / "classification_best.joblib"

# model name in the results CSV -> module that has build_model(params)
MODEL_MODULES = {
    "random_forest": "src.classification.random_forest",
    "xgboost": "src.classification.xgb_classifier",
    "logistic_regression_df2": "src.classification.logistic_regression",   # Farah
    }


def select_best(n_train=None, path: Path = RESULTS_CSV) -> dict:
    """Pick the deployed model from the tuned rows of the results CSV (CV scores only).

    n_train: keep only rows produced on the current training set, so results from
    an older preprocessing / split are not compared with the current ones.
    """
    table = pd.read_csv(path)
    # only deployable models: the clean (df2) versions listed in MODEL_MODULES;
    # comparison runs such as "xgboost_df" (leaky feature set) are never selected
    tuned = table[(table["stage"] == "tuned") & table["model"].isin(MODEL_MODULES)]
    if n_train is not None:
        tuned = tuned[tuned["n_train"] == n_train]
    if tuned.empty:
        raise ValueError("No tuned models found in the results CSV.")

    best_f1 = tuned["cv_f1"].max()
    tied = tuned[tuned["cv_f1"] >= best_f1 - TIE_MARGIN]
    winner = tied.sort_values("cv_roc_auc", ascending=False).iloc[0]

    choice = {
        "model": winner["model"],
        "params": json.loads(winner["params"]),
        "cv": {k: float(winner[k]) for k in
               ["cv_accuracy", "cv_precision", "cv_recall", "cv_f1",
                "cv_f1_not_canceled", "cv_roc_auc"] if k in winner and pd.notna(winner[k])},
        "candidates": tuned[["model", "cv_f1", "cv_roc_auc"]].to_dict("records"),
        "tied_with": [m for m in tied["model"] if m != winner["model"]],
        "rule": (f"highest CV F1; models within {TIE_MARGIN} F1 of the best are tied "
                 "and the tie is broken by higher CV ROC-AUC"),
    }
    return choice


def final_test(choice: dict, X_train, y_train, X_test, y_test) -> dict:
    """Fit the selected model on the full training set, evaluate ONCE on the test set, save it."""
    module = importlib.import_module(MODEL_MODULES[choice["model"]])
    pipe = module.build_model(choice["params"]).fit(X_train, y_train)

    predicted = pipe.predict(X_test)
    probability = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    test = {
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted),
        "recall": recall_score(y_test, predicted),
        "f1": f1_score(y_test, predicted),
        "f1_not_canceled": f1_score(y_test, predicted, pos_label=0),
        "roc_auc": roc_auc_score(y_test, probability),
        "pr_auc": average_precision_score(y_test, probability),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }
    test = {k: (round(float(v), 4) if not isinstance(v, dict) else v) for k, v in test.items()}

    # Save the fitted pipeline (preprocessing + model) for the CLI and the app
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, ARTIFACT)

    report = {**choice, "test": test, "n_train": len(X_train), "n_test": len(X_test),
              "decision_threshold": 0.5, "artifact": str(ARTIFACT.relative_to(ROOT))}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "final_model.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)

    _plots(pipe, X_test, y_test, choice["model"])
    return report


def _plots(pipe, X_test, y_test, name):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test, ax=ax, cmap="Blues",
                                          display_labels=["Not canceled", "Canceled"])
    ax.set_title(f"{name}: confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "final_confusion_matrix.png", dpi=150)
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=axes[0], name=name)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set_title("ROC curve (test set)")
    PrecisionRecallDisplay.from_estimator(pipe, X_test, y_test, ax=axes[1], name=name)
    axes[1].set_title("Precision-recall curve (test set)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "final_roc_pr_curves.png", dpi=150)
    plt.show()
