"""PCA for the classification task (owner: Habiba).

1. explained_variance()      -> how much variance each number of components keeps
2. plot_explained_variance() -> the curve for the report (saved to outputs/classification/)
3. with_pca()                -> Pipeline: preprocessing -> PCA -> model (for the with/without comparison)

PCA needs scaled numeric input, so it uses the 'lin' preprocessing
(StandardScaler + one-hot), not the 'tree' one (label codes, no scaling).
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

from src.classification.experiment import ROOT, SEED
# TEMPORARY: switch to src.preprocessing.classification_preprocessing when Farah pushes it
from src.classification.temp_preprocessing import build_preprocessor

VERSION = "df2"
KIND = "lin"
VARIANCE_TARGET = 0.95          # keep the smallest number of components that explains 95%
OUT_DIR = ROOT / "outputs" / "classification"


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
