"""PCA for the classification task (owner: Habiba).

1. explained_variance()      -> how much variance each number of components keeps
2. plot_explained_variance() -> the curve for the report (saved to outputs/classification/)
3. with_pca()                -> Pipeline: preprocessing -> PCA -> model (for the with/without comparison)
4. compare_pca()             -> 5-fold CV of the tuned model with and without PCA, saved to
                                outputs/classification/pca_comparison.csv (shared with Farah's LR/LDA rows)
5. plot_pca_comparison()     -> bar chart of CV F1 per model, original vs PCA

PCA needs scaled numeric input, so it uses the 'lin' preprocessing
(StandardScaler + one-hot), not the 'tree' one (label codes, no scaling).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.classification.experiment import ROOT, SEED, cv_scores
# TEMPORARY: switch to src.preprocessing.classification_preprocessing when Farah pushes it
from src.classification.temp_preprocessing import build_preprocessor

VERSION = "df2"
KIND = "lin"
VARIANCE_TARGET = 0.95          # keep the smallest number of components that explains 95%
OUT_DIR = ROOT / "outputs" / "classification"
PCA_CSV = OUT_DIR / "pca_comparison.csv"
PCA_COLUMNS = ["model", "features", "n_features",
               "cv_accuracy", "cv_precision", "cv_recall", "cv_f1", "cv_roc_auc"]


def explained_variance(X_train, target=VARIANCE_TARGET) -> dict:
    """Fit preprocessing + full PCA on the TRAINING data only and return the curve."""
    Z = build_preprocessor(VERSION, KIND).fit_transform(X_train)
    pca = PCA(random_state=SEED).fit(Z)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumulative, target) + 1)

    info = {
        "n_features_after_preprocessing": int(Z.shape[1]),
        "variance_target": target,
        "n_components": n_components,
        "variance_kept": round(float(cumulative[n_components - 1]), 4),
        "components_for_80_90_95_99": {
            str(t): int(np.searchsorted(cumulative, t) + 1) for t in (0.80, 0.90, 0.95, 0.99)
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "pca_components.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    info["cumulative"] = cumulative
    return info


def plot_explained_variance(info, path=None):
    """Cumulative explained variance curve with the chosen number of components marked."""
    import matplotlib.pyplot as plt

    path = path or OUT_DIR / "pca_explained_variance.png"
    cumulative = info["cumulative"]
    n = info["n_components"]
    x = np.arange(1, len(cumulative) + 1)

    plt.figure(figsize=(7, 4))
    plt.plot(x, cumulative, marker=".", label="cumulative explained variance")
    plt.axhline(info["variance_target"], color="gray", linestyle="--",
                label=f"{info['variance_target']:.0%} target")
    plt.axvline(n, color="tab:orange", linestyle=":", label=f"{n} components")
    plt.xlabel("Number of principal components")
    plt.ylabel("Cumulative explained variance")
    plt.title(f"PCA on {info['n_features_after_preprocessing']} preprocessed features")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def with_pca(build_model, n_components, params=None):
    """Same classifier as build_model(params), but preprocessing -> PCA -> model.

    PCA is a pipeline step, so inside cross-validation it is re-fitted on the
    training folds only (no leakage from the validation fold).
    """
    model = build_model(params).named_steps["model"]
    return Pipeline([
        ("prep", build_preprocessor(VERSION, KIND)),
        ("pca", PCA(n_components=n_components, random_state=SEED)),
        ("model", model),
    ])


def load_best_params(name) -> dict:
    """Best hyperparameters saved by tune_optuna() in outputs/classification/<name>_tuning.json."""
    with open(OUT_DIR / f"{name}_tuning.json", encoding="utf-8") as fh:
        return json.load(fh)["best_params"]


def log_pca_result(row: dict, path=PCA_CSV) -> pd.DataFrame:
    """Write one row to pca_comparison.csv (replaces an existing row with the same model + features)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([{c: row.get(c) for c in PCA_COLUMNS}])
    if path.exists():
        old = pd.read_csv(path)
        same = (old["model"] == row["model"]) & (old["features"] == row["features"])
        new = pd.concat([old[~same], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def compare_pca(name, build_model, X, y, n_components) -> pd.DataFrame:
    """Tuned model with its own preprocessing vs the same model with preprocessing -> PCA -> model.

    Both use the best params from tuning and the same 5 CV folds (train data only).
    """
    params = load_best_params(name)

    original = build_model(params)
    n_original = original.named_steps["prep"].fit(X).transform(X.head()).shape[1]
    row = {"model": name, "features": "original", "n_features": n_original}
    row.update(cv_scores(original, X, y))
    log_pca_result(row)

    row = {"model": name, "features": f"pca_{n_components}", "n_features": n_components}
    row.update(cv_scores(with_pca(build_model, n_components, params), X, y))
    return log_pca_result(row)


def plot_pca_comparison(path=None, metric="cv_f1"):
    """Grouped bar chart from pca_comparison.csv (includes every model saved so far)."""
    import matplotlib.pyplot as plt

    path = path or OUT_DIR / "pca_comparison.png"
    table = pd.read_csv(PCA_CSV).pivot(index="model", columns="features", values=metric)
    ax = table.plot.bar(figsize=(7, 4), rot=0)
    ax.set_ylabel(metric.replace("cv_", "CV ").upper() if metric == "cv_f1" else metric)
    ax.set_xlabel("")
    ax.set_title("With vs without PCA (tuned models, 5-fold CV)")
    ax.set_ylim(0, max(0.8, table.max().max() + 0.05))
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()
    return table
