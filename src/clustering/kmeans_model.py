"""K-Means clustering plus the generic profile / post-hoc helpers shared by all algorithms.

BASELINE  = KMeans with library defaults and ``n_clusters = clustering.k_baseline``
            (only ``random_state = clustering.seed`` is fixed, for reproducibility).
OPTIMIZED = best (k, n_init) from ``src.tuning.clustering_search.grid_search``
            scored by unsupervised criteria only (added in Phase C).

IsCanceled is never used to fit or select anything; it only feeds the separate
post-hoc file written by ``save_posthoc_cancel_rate``.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Mapping, Sequence

# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from src.evaluation.clustering_metrics import as_dense, internal_scores, resolve_path, results_row

ALGORITHM = "kmeans"
POSTHOC_NOTE = "post-hoc check only, not used for any decision"


def clustering_cfg(cfg: Mapping) -> Mapping:
    """Accept either the full config or just its ``clustering`` block."""
    return cfg["clustering"] if "clustering" in cfg else cfg


def _kmeans_kwargs(params: Mapping) -> dict:
    """Map config/grid names to KMeans arguments (``k`` -> ``n_clusters``)."""
    kwargs = dict(params)
    if "k" in kwargs:
        kwargs["n_clusters"] = kwargs.pop("k")
    return kwargs


def fit_final(X, params: Mapping, seed: int) -> tuple[KMeans, np.ndarray]:
    """Fit KMeans with ``params`` (grid names, e.g. ``{"k": 5, "n_init": 10}``) and ``seed``."""
    model = KMeans(**_kmeans_kwargs(params), random_state=seed)
    labels = model.fit_predict(as_dense(X))
    return model, labels


def run_kmeans_baseline(X, cfg: Mapping, features_used: Sequence[str] | None = None) -> dict:
    """Untuned KMeans (library defaults) with ``k_baseline`` clusters.

    Returns a dict with ``model``, ``labels``, ``scores`` and the results ``row``
    (stage "baseline", inertia as the extra metric).
    """
    c = clustering_cfg(cfg)
    seed, k = int(c["seed"]), int(c["k_baseline"])
    X = as_dense(X)

    start = time.perf_counter()
    model, labels = fit_final(X, {"k": k}, seed)
    fit_seconds = time.perf_counter() - start

    scores = internal_scores(X, labels, seed=seed, sample_size=c.get("silhouette_sample"))
    params = {"k": k, "init": model.init, "n_init": model.n_init, "random_state": seed}
    row = results_row(
        ALGORITHM, "baseline", int(np.unique(labels).size), params, scores,
        fit_seconds, X.shape[0], features_used,
        extra_name="inertia", extra_value=float(model.inertia_),
    )
    return {"model": model, "labels": labels, "scores": scores, "row": row, "params": params}


def profile_clusters(
    df: pd.DataFrame,
    labels,
    algorithm: str,
    numeric: Sequence[str] | None = None,
    categorical: Sequence[str] | None = None,
    output_dir: str | Path = "outputs/clustering",
) -> pd.DataFrame:
    """Describe each cluster on the original (unscaled) columns of ``df``.

    One row per cluster with ``cluster``, ``size``, ``share``; every numeric
    column keeps its original name and holds the cluster mean; every categorical
    column keeps its original name and holds the most common category, with its
    within-cluster share in ``<column>_share``. If ``numeric``/``categorical`` are
    not given they are inferred from dtypes. Saved to
    ``<output_dir>/cluster_profiles_<algorithm>.csv``.
    """
    labels = np.asarray(labels)
    if len(labels) != len(df):
        raise ValueError(f"labels ({len(labels)}) and df ({len(df)}) are not aligned")
    if numeric is None:
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
                   and not pd.api.types.is_bool_dtype(df[c])]
    if categorical is None:
        categorical = [c for c in df.columns if c not in set(numeric)]

    frame = df.reset_index(drop=True)
    rows = []
    for cluster in np.unique(labels):
        part = frame.loc[labels == cluster]
        row = {"cluster": int(cluster), "size": int(len(part)), "share": len(part) / len(frame)}
        for col in numeric:
            row[col] = float(part[col].mean())
        for col in categorical:
            counts = part[col].astype("object").value_counts(dropna=False)
            row[col] = counts.index[0] if len(counts) else None
            row[f"{col}_share"] = float(counts.iloc[0] / len(part)) if len(counts) else float("nan")
        rows.append(row)
    profile = pd.DataFrame(rows)

    out = resolve_path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    profile.to_csv(out / f"cluster_profiles_{algorithm}.csv", index=False)
    return profile


def save_posthoc_cancel_rate(
    labels,
    posthoc: pd.DataFrame,
    algorithm: str,
    output_dir: str | Path = "outputs/clustering",
) -> pd.DataFrame:
    """Cancellation rate per cluster, written AFTER clustering for interpretation only.

    ``posthoc`` must contain ``IsCanceled`` aligned row-for-row with the labels.
    The result is saved to ``<output_dir>/posthoc_cancel_rate_<algorithm>.csv``
    with a ``note`` column; nothing in the pipeline reads this file back.
    """
    labels = np.asarray(labels)
    if len(labels) != len(posthoc):
        raise ValueError(f"labels ({len(labels)}) and posthoc ({len(posthoc)}) are not aligned")
    canceled = pd.to_numeric(posthoc["IsCanceled"], errors="coerce").to_numpy()
    table = (
        pd.DataFrame({"cluster": labels, "IsCanceled": canceled})
        .groupby("cluster")["IsCanceled"]
        .agg(n_bookings="size", cancel_rate="mean")
        .reset_index()
    )
    table["overall_cancel_rate"] = float(np.nanmean(canceled))
    table["note"] = POSTHOC_NOTE

    out = resolve_path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"posthoc_cancel_rate_{algorithm}.csv", index=False)
    return table
