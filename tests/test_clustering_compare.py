"""Unit tests for Phase C: optimized clustering runners, plots, and comparison engine."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from src.clustering.agglomerative_model import run_agglomerative_baseline, run_agglomerative_optimized
from src.clustering.compare import build_comparison
from src.clustering.gmm_model import run_gmm_baseline, run_gmm_optimized
from src.clustering.kmeans_model import run_kmeans_baseline, run_kmeans_optimized
from src.evaluation.clustering_metrics import append_results


def _synth_cfg(tmp_path) -> dict:
    return {
        "clustering": {
            "seed": 42,
            "k_baseline": 3,
            "silhouette_sample": 300,
            "pca_sample": 200,
            "output_dir": str(tmp_path / "out"),
            "artifact_dir": str(tmp_path / "art"),
            "selection": {"primary": "silhouette", "secondary": "davies_bouldin"},
            "kmeans": {"k": [2, 3, 4], "n_init": [5, 10]},
            "gmm": {"n_components": [2, 3, 4], "covariance_type": ["full", "diag"]},
            "agglomerative": {
                "n_clusters": [2, 3, 4],
                "linkage": ["ward", "average"],
                "sample_size": 180,
                "dendrogram_sample": 100,
            },
        }
    }


def _blobs() -> np.ndarray:
    res = make_blobs(n_samples=240, centers=4, n_features=4, cluster_std=0.6, random_state=42)
    return np.asarray(res[0], dtype=float)


def test_kmeans_optimized_writes_tuning_artifact_and_plot(tmp_path):
    X = _blobs()
    cfg = _synth_cfg(tmp_path)
    out = run_kmeans_optimized(X, cfg, features_used=["f0", "f1", "f2", "f3"])

    assert out["row"]["stage"] == "optimized"
    assert len(out["trials_df"]) == 6  # 3 k x 2 n_init
    assert out["best"]["n_clusters"] == 4  # 4 clean blobs
    assert (tmp_path / "out" / "tuning_kmeans.csv").exists()
    assert (tmp_path / "out" / "best_config_kmeans.json").exists()
    assert (tmp_path / "out" / "figures" / "kmeans_k_selection.png").exists()
    assert (tmp_path / "art" / "kmeans_best.joblib").exists()


def test_gmm_optimized_writes_bic_aic_confidence_and_artifact(tmp_path):
    X = _blobs()
    cfg = _synth_cfg(tmp_path)
    out = run_gmm_optimized(X, cfg, features_used=["f0", "f1", "f2", "f3"])

    assert out["row"]["stage"] == "optimized"
    assert len(out["trials_df"]) == 6  # 3 n_components x 2 covariance_type
    assert {"bic", "aic"}.issubset(out["trials_df"].columns)
    assert (tmp_path / "out" / "tuning_gmm.csv").exists()
    assert (tmp_path / "out" / "best_config_gmm.json").exists()
    assert (tmp_path / "out" / "gmm_confidence.csv").exists()
    assert (tmp_path / "out" / "figures" / "gmm_bic_aic.png").exists()
    assert (tmp_path / "art" / "gmm_best.joblib").exists()


def test_agglomerative_optimized_writes_dendrogram_and_artifact(tmp_path):
    X = _blobs()
    cfg = _synth_cfg(tmp_path)
    out = run_agglomerative_optimized(X, cfg, features_used=["f0", "f1", "f2", "f3"])

    assert out["row"]["stage"] == "optimized"
    assert len(out["trials_df"]) == 6  # 3 n_clusters x 2 linkage
    assert len(out["labels"]) == len(X)
    assert out["params"]["scored_on"] == "sample"
    assert (tmp_path / "out" / "tuning_agglomerative.csv").exists()
    assert (tmp_path / "out" / "best_config_agglomerative.json").exists()
    assert (tmp_path / "out" / "figures" / "agglomerative_dendrogram.png").exists()
    assert (tmp_path / "art" / "agglomerative_best.joblib").exists()


def test_build_comparison_pairs_baseline_and_optimized(tmp_path):
    X = _blobs()
    cfg = _synth_cfg(tmp_path)
    rows = [
        run_kmeans_baseline(X, cfg)["row"],
        run_kmeans_optimized(X, cfg)["row"],
        run_gmm_baseline(X, cfg)["row"],
        run_gmm_optimized(X, cfg)["row"],
        run_agglomerative_baseline(X, cfg)["row"],
        run_agglomerative_optimized(X, cfg)["row"],
    ]
    res_path = tmp_path / "out" / "results_clustering.csv"
    append_results(rows, res_path)

    comp = build_comparison(res_path, output_dir=tmp_path / "out")
    assert len(comp) == 3
    assert set(comp["algorithm"]) == {"kmeans", "gmm", "agglomerative"}
    assert "silhouette_delta" in comp.columns
    assert "davies_bouldin_delta" in comp.columns
    assert list(comp["rank"]) == [1, 2, 3]
    assert (tmp_path / "out" / "comparison_clustering.csv").exists()
    assert (tmp_path / "out" / "figures" / "clustering_comparison.png").exists()


def test_rank_trials_respects_min_cluster_share():
    from src.tuning.clustering_search import rank_trials

    trials = pd.DataFrame(
        [
            {"params": '{"k": 2}', "n_clusters": 2, "min_cluster_share": 0.003, "silhouette": 0.65, "davies_bouldin": 0.5},
            {"params": '{"k": 5}', "n_clusters": 5, "min_cluster_share": 0.11, "silhouette": 0.18, "davies_bouldin": 1.7},
        ]
    )
    ranked = rank_trials(trials, {"primary": "silhouette", "secondary": "davies_bouldin", "min_cluster_share": 0.02})
    assert ranked.iloc[0]["n_clusters"] == 5
    assert bool(ranked.iloc[0]["meets_min_share"]) is True
    assert bool(ranked.iloc[1]["meets_min_share"]) is False
