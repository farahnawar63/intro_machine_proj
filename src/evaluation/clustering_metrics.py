"""Internal (unsupervised) clustering metrics and the shared results table.

Only label-free criteria live here: silhouette (higher is better) and
Davies-Bouldin (lower is better). No supervised label (e.g. IsCanceled) is
accepted or used by any function in this module.

Results schema (outputs/clustering/results_clustering.csv), in this exact order:
    algorithm, stage, n_clusters, params, silhouette, davies_bouldin,
    extra_metric_name, extra_metric_value, fit_seconds, n_samples, features_used
A row is identified by (algorithm, stage, n_clusters, params); re-running the
same configuration replaces the old row instead of duplicating it.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score

REPO_ROOT = Path(__file__).resolve().parents[2]

RESULTS_COLUMNS = [
    "algorithm",
    "stage",
    "n_clusters",
    "params",
    "silhouette",
    "davies_bouldin",
    "extra_metric_name",
    "extra_metric_value",
    "fit_seconds",
    "n_samples",
    "features_used",
]
RESULTS_KEY = ["algorithm", "stage", "n_clusters", "params"]


def resolve_path(path: str | Path) -> Path:
    """Return ``path`` as an absolute path; relative paths are taken from the repo root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def as_dense(X) -> np.ndarray:
    """Return X as a dense float ndarray (ColumnTransformer output can be sparse).

    This is a storage-format conversion only; no values are changed.
    """
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=float)


def _to_builtin(obj):
    """JSON fallback that turns numpy scalars into plain Python values."""
    if hasattr(obj, "item"):
        return obj.item()
    return str(obj)


def params_to_str(params: Mapping | None) -> str:
    """Canonical JSON text for a parameter dict (sorted keys, so it is a stable key)."""
    return json.dumps(dict(params or {}), sort_keys=True, default=_to_builtin)


def internal_scores(X, labels, seed: int, sample_size: int | None) -> dict:
    """Silhouette and Davies-Bouldin for one labelling.

    Silhouette is O(n^2), so it is computed on a random subset of ``sample_size``
    rows drawn with ``random_state=seed`` (whole data if n <= sample_size).
    Davies-Bouldin is O(n * k) and uses all rows. Both are NaN when the labelling
    has fewer than 2 clusters (or as many clusters as rows), where they are undefined.
    """
    X = as_dense(X)
    labels = np.asarray(labels)
    n = labels.shape[0]
    n_clusters = np.unique(labels).size
    if n_clusters < 2 or n_clusters >= n:
        return {"silhouette": float("nan"), "davies_bouldin": float("nan")}

    sample = None if sample_size is None or sample_size >= n else int(sample_size)
    try:
        sil = float(silhouette_score(X, labels, sample_size=sample, random_state=seed))
    except ValueError:  # e.g. the random subset happened to contain one cluster
        sil = float("nan")
    dbi = float(davies_bouldin_score(X, labels))
    return {"silhouette": sil, "davies_bouldin": dbi}


def results_row(
    algorithm: str,
    stage: str,
    n_clusters: int,
    params: Mapping | None,
    scores: Mapping,
    fit_seconds: float,
    n_samples: int,
    features_used: Sequence[str] | str | None,
    extra_name: str | None = None,
    extra_value: float | None = None,
) -> dict:
    """Build one results row with exactly ``RESULTS_COLUMNS`` as keys."""
    if features_used is None:
        features_text = ""
    elif isinstance(features_used, str):
        features_text = features_used
    else:
        features_text = ";".join(map(str, features_used))
    return {
        "algorithm": str(algorithm),
        "stage": str(stage),
        "n_clusters": int(n_clusters),
        "params": params_to_str(params),
        "silhouette": float(scores.get("silhouette", math.nan)),
        "davies_bouldin": float(scores.get("davies_bouldin", math.nan)),
        "extra_metric_name": extra_name if extra_name is not None else "",
        "extra_metric_value": float(extra_value) if extra_value is not None else math.nan,
        "fit_seconds": float(fit_seconds),
        "n_samples": int(n_samples),
        "features_used": features_text,
    }


def append_results(rows: Iterable[Mapping], path: str | Path) -> pd.DataFrame:
    """Merge ``rows`` into the results CSV at ``path`` and return the full table.

    Existing rows with the same (algorithm, stage, n_clusters, params) are
    replaced by the new ones (latest run wins), so the file never holds duplicates.
    """
    path = resolve_path(path)
    new = pd.DataFrame(list(rows), columns=RESULTS_COLUMNS)
    if path.exists():
        old = pd.read_csv(path, dtype={"params": str, "extra_metric_name": str})
        old = old.reindex(columns=RESULTS_COLUMNS)
        table = pd.concat([old, new], ignore_index=True)
    else:
        table = new
    table["extra_metric_name"] = table["extra_metric_name"].fillna("")
    table["n_clusters"] = table["n_clusters"].astype(int)
    table = table.drop_duplicates(subset=RESULTS_KEY, keep="last").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table
