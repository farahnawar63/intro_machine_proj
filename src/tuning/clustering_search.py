"""Systematic, unsupervised hyper-parameter search for clustering models.

Search space
    ``grid`` is a dict ``{param_name: [values, ...]}`` read from config.yaml
    (``clustering.<algorithm>``); nothing is hard-coded here. Every combination
    in ``itertools.product`` of the value lists is fitted exactly once.

Metric / selection rule (unsupervised only)
    Each fit is scored with internal criteria on the features X:
      * primary   = ``selection["primary"]``   (default silhouette, higher is better)
      * secondary = ``selection["secondary"]`` (default Davies-Bouldin, lower is better)
      * tie-break = fewer clusters, then search order.
    Trials with an undefined (NaN) primary score are ranked last.
    Optional ``extra_fn`` adds reporting-only columns (e.g. inertia, BIC, AIC);
    these never affect the ranking.

No supervised label (IsCanceled or any other outcome) is accepted by, or used
in, this module.

Outputs
    <output_dir>/tuning_<algorithm>.csv       one row per trial, with its rank
    <output_dir>/best_config_<algorithm>.json best params, scores and the rule used
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from src.evaluation.clustering_metrics import internal_scores, params_to_str, resolve_path

# Direction of each supported internal criterion: True means "higher is better".
HIGHER_IS_BETTER = {"silhouette": True, "davies_bouldin": False, "calinski_harabasz": True}
DEFAULT_SELECTION = {"primary": "silhouette", "secondary": "davies_bouldin"}


def rank_trials(trials: pd.DataFrame, selection: Mapping | None = None) -> pd.DataFrame:
    """Sort trials by validity (min_cluster_share), primary, secondary, then fewer clusters."""
    selection = {**DEFAULT_SELECTION, **(selection or {})}
    primary, secondary = selection["primary"], selection["secondary"]
    min_share = selection.get("min_cluster_share")
    for metric in (primary, secondary):
        if metric not in HIGHER_IS_BETTER:
            raise ValueError(f"Unsupported selection metric: {metric!r}")
    work = trials.assign(_order=np.arange(len(trials)))
    sort_cols = [primary, secondary, "n_clusters", "_order"]
    asc = [not HIGHER_IS_BETTER[primary], not HIGHER_IS_BETTER[secondary], True, True]
    if min_share is not None and "min_cluster_share" in work.columns:
        work["meets_min_share"] = work["min_cluster_share"] >= float(min_share)
        sort_cols = ["meets_min_share"] + sort_cols
        asc = [False] + asc
    ranked = work.sort_values(
        by=sort_cols,
        ascending=asc,
        na_position="last",
        kind="mergesort",
    )
    ranked = ranked.drop(columns="_order").reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    return ranked


def grid_search(
    fit_fn: Callable[[dict], tuple],
    grid: Mapping[str, list],
    X,
    seed: int,
    sample_size: int | None,
    selection: Mapping | None,
    algorithm: str,
    *,
    extra_fn: Callable[[object, object], Mapping] | None = None,
    output_dir: str | Path = "outputs/clustering",
) -> tuple[pd.DataFrame, dict]:
    """Fit every combination of ``grid`` and pick the best by internal criteria.

    Parameters
    ----------
    fit_fn : callable(params) -> (model, labels)
        Fits one configuration on X and returns the fitted model and its labels.
    grid : dict of lists
        Search space, e.g. ``{"k": [2, ..., 10], "n_init": [10, 20]}``.
    X : array-like
        Feature matrix the labels refer to (used only for scoring).
    seed, sample_size :
        Passed to ``internal_scores`` (silhouette subsample size and its seed).
    selection : dict
        ``{"primary": ..., "secondary": ...}``; see module docstring.
    algorithm : str
        Name used in the output file names.
    extra_fn : callable(model, X) -> dict, optional
        Reporting-only metrics added as columns (not used for ranking).
    output_dir : path
        Folder for the CSV/JSON outputs (relative paths are from the repo root).

    Returns
    -------
    trials_df : DataFrame, one ranked row per combination.
    best : dict with the winning params, its scores and the rule/search space.
    """
    selection = {**DEFAULT_SELECTION, **(selection or {})}
    names = list(grid.keys())
    records = []
    for values in itertools.product(*(list(grid[name]) for name in names)):
        params = dict(zip(names, values))
        start = time.perf_counter()
        model, labels = fit_fn(params)
        fit_seconds = time.perf_counter() - start
        labels = np.asarray(labels)
        _, counts = np.unique(labels, return_counts=True)
        min_cluster_share = float(counts.min() / labels.shape[0]) if labels.shape[0] > 0 else 0.0
        scores = internal_scores(X, labels, seed=seed, sample_size=sample_size)
        record = {
            **params,
            "params": params_to_str(params),
            "n_clusters": int(counts.size),
            "min_cluster_share": min_cluster_share,
            **scores,
            "fit_seconds": fit_seconds,
            "n_samples": int(labels.shape[0]),
        }
        if extra_fn is not None:
            record.update({key: float(val) for key, val in extra_fn(model, X).items()})
        records.append(record)

    trials_df = rank_trials(pd.DataFrame(records), selection)
    top = trials_df.iloc[0]
    best = {
        "algorithm": algorithm,
        "params": json.loads(top["params"]),
        "n_clusters": int(top["n_clusters"]),
        "silhouette": _plain(top["silhouette"]),
        "davies_bouldin": _plain(top["davies_bouldin"]),
        "selection": {**selection, "tie_break": "fewer clusters, then search order"},
        "search_space": {name: [_plain(v) for v in grid[name]] for name in names},
        "n_trials": int(len(trials_df)),
        "silhouette_sample": sample_size,
        "seed": seed,
    }

    out = resolve_path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trials_df.to_csv(out / f"tuning_{algorithm}.csv", index=False)
    with open(out / f"best_config_{algorithm}.json", "w", encoding="utf-8") as fh:
        json.dump(best, fh, indent=2)
    return trials_df, best


def _plain(value):
    """numpy scalar -> plain Python value (for JSON)."""
    return value.item() if hasattr(value, "item") else value
