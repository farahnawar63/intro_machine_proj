"""Gaussian Mixture Model (GMM) clustering.

BASELINE  = GaussianMixture with library defaults, n_components = clustering.k_baseline,
            random_state = clustering.seed (stage "baseline", BIC as extra metric).
OPTIMIZED = best (n_components, covariance_type) from grid_search (added in Phase C).

IsCanceled is never used for fitting or model selection.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Mapping, Sequence

# pyrefly: ignore[missing-import]
import numpy as np
from sklearn.mixture import GaussianMixture

from src.evaluation.clustering_metrics import as_dense, internal_scores, results_row

ALGORITHM = "gmm"


def clustering_cfg(cfg: Mapping) -> Mapping:
    """Accept either the full config or just its ``clustering`` block."""
    return cfg["clustering"] if "clustering" in cfg else cfg


def fit_final(X, params: Mapping, seed: int) -> tuple[GaussianMixture, np.ndarray]:
    """Fit GaussianMixture with ``params`` and ``seed``; return (model, labels)."""
    kwargs = dict(params)
    model = GaussianMixture(**kwargs, random_state=seed)
    X = as_dense(X)
    labels = model.fit_predict(X)
    return model, labels


def run_gmm_baseline(X, cfg: Mapping, features_used: Sequence[str] | None = None) -> dict:
    """Untuned GaussianMixture baseline with ``k_baseline`` components and default full covariance.

    Returns a dict with ``model``, ``labels``, ``scores`` and results ``row``
    (stage "baseline", BIC as extra metric).
    """
    c = clustering_cfg(cfg)
    seed = int(c["seed"])
    k = int(c["k_baseline"])
    X = as_dense(X)

    start = time.perf_counter()
    model, labels = fit_final(X, {"n_components": k}, seed)
    fit_seconds = time.perf_counter() - start

    scores = internal_scores(X, labels, seed=seed, sample_size=c.get("silhouette_sample"))
    bic_val = float(model.bic(X))
    params = {
        "covariance_type": model.covariance_type,
        "init_params": model.init_params,
        "n_components": k,
        "random_state": seed,
    }
    row = results_row(
        ALGORITHM,
        "baseline",
        int(np.unique(labels).size),
        params,
        scores,
        fit_seconds,
        X.shape[0],
        features_used,
        extra_name="bic",
        extra_value=bic_val,
    )
    return {
        "model": model,
        "labels": labels,
        "scores": scores,
        "row": row,
        "params": params,
    }
