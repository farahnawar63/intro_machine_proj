"""HDBSCAN (density-based hierarchical) clustering with reproducible subsampling.

HDBSCAN discovers dense clusters automatically without requiring ``k`` ahead of
time and labels sparse / outlier points as noise (``-1``).

To keep runtime fast and memory bounded on ~78k rows, a reproducible sample of
``sample_size`` rows is drawn with ``seed`` (saved to ``hdbscan_sample_idx.csv``).
Remaining rows are assigned via 1-nearest-neighbour to the sample so that both
clusters and the noise (``-1``) region are preserved across the full dataset for
profiling and PCA plots. Internal validation scores (silhouette, Davies-Bouldin)
are computed strictly on the non-noise points of the sample, and ``noise_share``
is logged as the extra metric.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Mapping, Sequence

# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.neighbors import KNeighborsClassifier

from src.clustering.agglomerative_model import sample_indices
from src.evaluation.clustering_metrics import as_dense, internal_scores, resolve_path, results_row

ALGORITHM = "hdbscan"


def clustering_cfg(cfg: Mapping) -> Mapping:
    """Accept either the full config or just its ``clustering`` block."""
    return cfg["clustering"] if "clustering" in cfg else cfg


def assign_all_rows(X, sample_idx: np.ndarray, sample_labels: np.ndarray) -> np.ndarray:
    """Assign all rows in X using the fitted sample labels.

    Rows in ``sample_idx`` keep their exact ``sample_labels`` (including ``-1``
    for noise). Remaining rows inherit the label of their nearest sampled point
    (1-NN in Euclidean space), preserving the cluster and noise proportions.
    """
    X = as_dense(X)
    sample_idx = np.asarray(sample_idx, dtype=int)
    sample_labels = np.asarray(sample_labels, dtype=int)
    n_samples = X.shape[0]

    labels = np.empty(n_samples, dtype=int)
    labels[sample_idx] = sample_labels

    mask = np.ones(n_samples, dtype=bool)
    mask[sample_idx] = False
    remaining_idx = np.where(mask)[0]

    if len(remaining_idx) > 0:
        if np.unique(sample_labels).size == 1:
            labels[remaining_idx] = sample_labels[0]
        else:
            nn = KNeighborsClassifier(n_neighbors=1, metric="euclidean", n_jobs=-1)
            nn.fit(X[sample_idx], sample_labels)
            labels[remaining_idx] = nn.predict(X[remaining_idx])

    return labels


def fit_final(X_sample, params: Mapping) -> tuple[HDBSCAN, np.ndarray]:
    """Fit HDBSCAN on a sample with ``params``; return (model, sample_labels)."""
    kwargs = {"copy": True, "n_jobs": -1, **dict(params)}
    model = HDBSCAN(**kwargs)
    X_sample = as_dense(X_sample)
    sample_labels = model.fit_predict(X_sample)
    return model, sample_labels


def run_hdbscan_baseline(
    X,
    cfg: Mapping,
    features_used: Sequence[str] | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Untuned HDBSCAN baseline on ``sample_size`` rows.

    Saves sampled indices to ``hdbscan_sample_idx.csv``.
    Assigns all rows via 1-NN to the sample for full profiling and PCA plots.
    Scores are computed strictly on non-noise points of the sample, with
    ``noise_share`` reported as the extra metric.
    """
    c = clustering_cfg(cfg)
    seed = int(c["seed"])
    h_cfg = c.get("hdbscan", {})
    sample_size = int(h_cfg.get("sample_size", 8000))
    min_cluster_size = int(h_cfg.get("baseline_min_cluster_size", 200))
    X = as_dense(X)

    # 1. Reproducible subsample
    sample_idx = sample_indices(X.shape[0], sample_size, seed)
    target_dir = output_dir if output_dir is not None else c.get("output_dir", "outputs/clustering")
    out = resolve_path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_idx": sample_idx}).to_csv(out / "hdbscan_sample_idx.csv", index=False)

    # 2. Fit on sample
    start = time.perf_counter()
    model, sample_labels = fit_final(X[sample_idx], {"min_cluster_size": min_cluster_size})
    fit_seconds = time.perf_counter() - start

    # 3. Assign all rows for full profiles & PCA plots
    all_labels = assign_all_rows(X, sample_idx, sample_labels)

    # 4. Internal scores strictly on non-noise points of the sample
    non_noise = sample_labels != -1
    noise_share = float((~non_noise).mean())
    n_clusters = int(len(set(sample_labels.tolist()) - {-1}))
    if n_clusters >= 2 and int(non_noise.sum()) > n_clusters:
        scores = internal_scores(
            X[sample_idx][non_noise],
            sample_labels[non_noise],
            seed=seed,
            sample_size=c.get("silhouette_sample"),
        )
    else:
        scores = {"silhouette": float("nan"), "davies_bouldin": float("nan")}

    params = {
        "min_cluster_size": min_cluster_size,
        "min_samples": model.min_samples,
        "sample_size": int(len(sample_idx)),
        "scored_on": "sample_non_noise",
    }
    row = results_row(
        ALGORITHM,
        "baseline",
        n_clusters,
        params,
        scores,
        fit_seconds,
        X.shape[0],
        features_used,
        extra_name="noise_share",
        extra_value=noise_share,
    )
    return {
        "model": model,
        "labels": all_labels,
        "sample_labels": sample_labels,
        "sample_idx": sample_idx,
        "noise_share": noise_share,
        "scores": scores,
        "row": row,
        "params": params,
    }
