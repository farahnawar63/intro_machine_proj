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
import joblib
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from src.clustering.plots import plot_gmm_information_criteria
from src.evaluation.clustering_metrics import as_dense, internal_scores, resolve_path, results_row
from src.tuning.clustering_search import grid_search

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


def run_gmm_optimized(
    X,
    cfg: Mapping,
    features_used: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
    artifact_dir: str | Path | None = None,
) -> dict:
    """Grid-search GMM over config ``gmm`` grid (n_components x covariance_type)."""
    c = clustering_cfg(cfg)
    seed = int(c["seed"])
    X = as_dense(X)
    out_dir = resolve_path(output_dir if output_dir is not None else c.get("output_dir", "outputs/clustering"))
    art_dir = resolve_path(artifact_dir if artifact_dir is not None else c.get("artifact_dir", "artifacts/clustering"))
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    gmm_cfg = c["gmm"]
    grid = {
        "n_components": list(gmm_cfg["n_components"]),
        "covariance_type": list(gmm_cfg["covariance_type"]),
    }

    trials_df, best = grid_search(
        fit_fn=lambda p: fit_final(X, p, seed),
        grid=grid,
        X=X,
        seed=seed,
        sample_size=c.get("silhouette_sample"),
        selection=c.get("selection"),
        algorithm=ALGORITHM,
        extra_fn=lambda m, X_: {"bic": float(m.bic(X_)), "aic": float(m.aic(X_))},
        output_dir=out_dir,
    )

    best_params = dict(best["params"])
    start = time.perf_counter()
    model, labels = fit_final(X, best_params, seed)
    fit_seconds = time.perf_counter() - start

    joblib.dump(model, art_dir / "gmm_best.joblib")
    plot_gmm_information_criteria(trials_df, out_dir / "figures" / "gmm_bic_aic.png")

    # Soft posterior assignment confidence per cluster
    max_proba = model.predict_proba(X).max(axis=1)
    conf_df = (
        pd.DataFrame({"cluster": labels, "max_proba": max_proba})
        .groupby("cluster")["max_proba"]
        .agg(
            n_bookings="size",
            mean_max_proba="mean",
            median_max_proba="median",
            share_above_90pct=lambda s: float((s >= 0.90).mean()),
        )
        .reset_index()
    )
    conf_df.to_csv(out_dir / "gmm_confidence.csv", index=False)

    scores = internal_scores(X, labels, seed=seed, sample_size=c.get("silhouette_sample"))
    bic_val = float(model.bic(X))
    logged_params = {**best_params, "init_params": model.init_params, "random_state": seed}
    row = results_row(
        ALGORITHM,
        "optimized",
        int(np.unique(labels).size),
        logged_params,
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
        "params": logged_params,
        "trials_df": trials_df,
        "best": best,
        "confidence": conf_df,
    }
