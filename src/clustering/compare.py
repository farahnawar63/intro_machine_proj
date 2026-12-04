"""Side-by-side comparison of baseline vs. optimized clustering models.

Reads ``outputs/clustering/results_clustering.csv``, pairs each algorithm's
baseline and optimized runs, computes deltas, ranks algorithms by the project's
unsupervised selection rule (Silhouette higher -> Davies-Bouldin lower -> fewer
clusters), saves ``comparison_clustering.csv`` and ``figures/clustering_comparison.png``.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.clustering.plots import plot_comparison
from src.evaluation.clustering_metrics import resolve_path


def build_comparison(
    results_path: str | Path = "outputs/clustering/results_clustering.csv",
    output_dir: str | Path = "outputs/clustering",
) -> pd.DataFrame:
    """Build baseline-vs-optimized comparison table and grouped bar chart."""
    res_path = resolve_path(results_path)
    df = pd.read_csv(res_path)

    base = df[df["stage"] == "baseline"].drop_duplicates(subset=["algorithm"], keep="last")
    opt = df[df["stage"] == "optimized"].drop_duplicates(subset=["algorithm"], keep="last")

    merged = pd.merge(
        base[["algorithm", "n_clusters", "silhouette", "davies_bouldin", "fit_seconds", "params"]],
        opt[["algorithm", "n_clusters", "silhouette", "davies_bouldin", "fit_seconds", "params"]],
        on="algorithm",
        how="outer",
        suffixes=("_baseline", "_optimized"),
    )

    comp = pd.DataFrame(
        {
            "algorithm": merged["algorithm"],
            "baseline_k": merged["n_clusters_baseline"],
            "baseline_silhouette": merged["silhouette_baseline"],
            "baseline_davies_bouldin": merged["davies_bouldin_baseline"],
            "baseline_fit_seconds": merged["fit_seconds_baseline"],
            "optimized_k": merged["n_clusters_optimized"],
            "optimized_silhouette": merged["silhouette_optimized"],
            "optimized_davies_bouldin": merged["davies_bouldin_optimized"],
            "optimized_fit_seconds": merged["fit_seconds_optimized"],
            "silhouette_delta": merged["silhouette_optimized"] - merged["silhouette_baseline"],
            "davies_bouldin_delta": merged["davies_bouldin_optimized"] - merged["davies_bouldin_baseline"],
            "best_params": merged["params_optimized"],
        }
    )

    comp = comp.sort_values(
        by=["optimized_silhouette", "optimized_davies_bouldin", "optimized_k"],
        ascending=[False, True, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    comp.insert(0, "rank", range(1, len(comp) + 1))

    out = resolve_path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out / "comparison_clustering.csv", index=False)

    if comp["baseline_silhouette"].notna().any() and comp["optimized_silhouette"].notna().any():
        plot_comparison(comp.dropna(subset=["baseline_silhouette", "optimized_silhouette"]),
                        out / "figures" / "clustering_comparison.png")

    return comp
