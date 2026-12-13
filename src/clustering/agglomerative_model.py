"""Agglomerative (hierarchical) clustering with reproducible subsampling.

Because fitting AgglomerativeClustering on all ~78k rows requires computing and
storing an O(n^2) pairwise distance matrix (~25 GB RAM), a documented,
reproducible sample of ``sample_size`` rows is drawn with ``seed``.

Remaining rows are assigned to the nearest sample-cluster centroid
(documented approximation) using ``assign_all_rows`` so that cluster profiles
and PCA plots represent the entire dataset. Internal validation scores
(silhouette, Davies-Bouldin) are computed strictly on the sample, and the
results row's ``params`` record this explicitly.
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
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import pairwise_distances_argmin

from src.clustering.plots import plot_dendrogram
from src.evaluation.clustering_metrics import as_dense, internal_scores, resolve_path, results_row
from src.tuning.clustering_search import grid_search

ALGORITHM = "agglomerative"


def clustering_cfg(cfg: Mapping) -> Mapping:
    """Accept either the full config or just its ``clustering`` block."""
    return cfg["clustering"] if "clustering" in cfg else cfg


def sample_indices(n_total: int, sample_size: int, seed: int) -> np.ndarray:
    """Draw a reproducible sorted row sample without replacement."""
    size = min(int(sample_size), int(n_total))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=size, replace=False))


def assign_all_rows(X, sample_idx: np.ndarray, sample_labels: np.ndarray) -> np.ndarray:
    """Assign all rows in X to clusters.

    Rows in ``sample_idx`` keep their exact ``sample_labels``. Remaining rows
    are assigned to the nearest sample-cluster centroid (Euclidean distance).
    """
    X = as_dense(X)
    sample_idx = np.asarray(sample_idx, dtype=int)
    sample_labels = np.asarray(sample_labels, dtype=int)
    n_samples = X.shape[0]

    labels = np.empty(n_samples, dtype=int)
    labels[sample_idx] = sample_labels

    clusters = np.unique(sample_labels)
    centroids = np.zeros((len(clusters), X.shape[1]), dtype=float)
    for idx, cluster in enumerate(clusters):
        centroids[idx] = X[sample_idx[sample_labels == cluster]].mean(axis=0)

    mask = np.ones(n_samples, dtype=bool)
    mask[sample_idx] = False
    remaining_idx = np.where(mask)[0]

    if len(remaining_idx) > 0:
        nearest_centroid_idx = pairwise_distances_argmin(X[remaining_idx], centroids)
        labels[remaining_idx] = clusters[nearest_centroid_idx]

    return labels


def fit_final(X_sample, params: Mapping) -> tuple[AgglomerativeClustering, np.ndarray]:
    """Fit AgglomerativeClustering on a sample with ``params``; return (model, sample_labels)."""
    kwargs = dict(params)
    model = AgglomerativeClustering(**kwargs)
    X_sample = as_dense(X_sample)
    sample_labels = model.fit_predict(X_sample)
    return model, sample_labels


def run_agglomerative_baseline(
    X,
    cfg: Mapping,
    features_used: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Untuned AgglomerativeClustering baseline (linkage="ward") on sample_size rows.

    Saves sampled indices to ``agglomerative_sample_idx.csv``.
    Assigns all rows to nearest centroid for full profiling.
    Scores are computed on the sample only and params state ``scored_on: sample``.
    """
    c = clustering_cfg(cfg)
    seed = int(c["seed"])
    k = int(c["k_baseline"])
    sample_size = int(c["agglomerative"]["sample_size"])
    X = as_dense(X)

    # 1. Reproducible subsample
    sample_idx = sample_indices(X.shape[0], sample_size, seed)
    target_dir = output_dir if output_dir is not None else c.get("output_dir", "outputs/clustering")
    out = resolve_path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_idx": sample_idx}).to_csv(out / "agglomerative_sample_idx.csv", index=False)

    # 2. Fit on sample
    start = time.perf_counter()
    model, sample_labels = fit_final(X[sample_idx], {"n_clusters": k, "linkage": "ward"})
    fit_seconds = time.perf_counter() - start

    # 3. Assign all rows for full profiles & PCA plots
    all_labels = assign_all_rows(X, sample_idx, sample_labels)

    # 4. Scores on sample only
    scores = internal_scores(X[sample_idx], sample_labels, seed=seed, sample_size=c.get("silhouette_sample"))

    params = {
        "linkage": "ward",
        "n_clusters": k,
        "sample_size": int(len(sample_idx)),
        "scored_on": "sample",
    }
    row = results_row(
        ALGORITHM,
        "baseline",
        int(np.unique(sample_labels).size),
        params,
        scores,
        fit_seconds,
        X.shape[0],
        features_used,
        extra_name="sample_size",
        extra_value=float(len(sample_idx)),
    )
    return {
        "model": model,
        "labels": all_labels,
        "sample_labels": sample_labels,
        "sample_idx": sample_idx,
        "scores": scores,
        "row": row,
        "params": params,
    }


def run_agglomerative_optimized(
    X,
    cfg: Mapping,
    features_used: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
    artifact_dir: str | Path | None = None,
) -> dict:
    """Grid-search AgglomerativeClustering over (n_clusters x linkage) on sample_size rows."""
    c = clustering_cfg(cfg)
    seed = int(c["seed"])
    agg_cfg = c["agglomerative"]
    sample_size = int(agg_cfg["sample_size"])
    dendro_size = int(agg_cfg.get("dendrogram_sample", 2000))
    X = as_dense(X)

    out_dir = resolve_path(output_dir if output_dir is not None else c.get("output_dir", "outputs/clustering"))
    art_dir = resolve_path(artifact_dir if artifact_dir is not None else c.get("artifact_dir", "artifacts/clustering"))
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    sample_idx = sample_indices(X.shape[0], sample_size, seed)
    pd.DataFrame({"sample_idx": sample_idx}).to_csv(out_dir / "agglomerative_sample_idx.csv", index=False)
    X_sample = X[sample_idx]

    grid = {
        "n_clusters": list(agg_cfg["n_clusters"]),
        "linkage": list(agg_cfg["linkage"]),
    }

    trials_df, best = grid_search(
        fit_fn=lambda p: fit_final(X_sample, p),
        grid=grid,
        X=X_sample,
        seed=seed,
        sample_size=c.get("silhouette_sample"),
        selection=c.get("selection"),
        algorithm=ALGORITHM,
        output_dir=out_dir,
    )

    best_params = dict(best["params"])
    start = time.perf_counter()
    model, sample_labels = fit_final(X_sample, best_params)
    fit_seconds = time.perf_counter() - start

    joblib.dump(model, art_dir / "agglomerative_best.joblib")

    dendro_idx = sample_indices(X.shape[0], dendro_size, seed)
    plot_dendrogram(X[dendro_idx], out_dir / "figures" / "agglomerative_dendrogram.png")

    all_labels = assign_all_rows(X, sample_idx, sample_labels)
    scores = internal_scores(X_sample, sample_labels, seed=seed, sample_size=c.get("silhouette_sample"))

    logged_params = {
        **best_params,
        "sample_size": int(len(sample_idx)),
        "scored_on": "sample",
    }
    row = results_row(
        ALGORITHM,
        "optimized",
        int(np.unique(sample_labels).size),
        logged_params,
        scores,
        fit_seconds,
        X.shape[0],
        features_used,
        extra_name="sample_size",
        extra_value=float(len(sample_idx)),
    )
    return {
        "model": model,
        "labels": all_labels,
        "sample_labels": sample_labels,
        "sample_idx": sample_idx,
        "scores": scores,
        "row": row,
        "params": logged_params,
        "trials_df": trials_df,
        "best": best,
    }
