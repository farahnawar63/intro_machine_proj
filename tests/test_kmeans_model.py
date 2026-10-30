"""K-Means baseline, profiling, post-hoc and PCA plot tests (synthetic make_blobs data only)."""
import sys
from pathlib import Path

# pyrefly: ignore[missing-import]
import numpy as np
# pyrefly: ignore[missing-import]
import pandas as pd
# pyrefly: ignore[missing-import]
import pytest
from sklearn.datasets import make_blobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.clustering.kmeans_model import (  # noqa: E402
    POSTHOC_NOTE,
    profile_clusters,
    run_kmeans_baseline,
    save_posthoc_cancel_rate,
)
from src.clustering.plots import plot_pca_2d  # noqa: E402
from src.evaluation.clustering_metrics import RESULTS_COLUMNS  # noqa: E402

CFG = {"clustering": {"seed": 42, "k_baseline": 5, "silhouette_sample": 300, "pca_sample": 400}}


@pytest.fixture(scope="module")
def data():
    blobs_res = make_blobs(n_samples=800, centers=5, n_features=4, random_state=42)
    X = np.asarray(blobs_res[0])
    rng = np.random.default_rng(42)
    df = pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"])
    df["cat"] = rng.choice(["A", "B", "C"], size=len(df))
    posthoc = pd.DataFrame({"IsCanceled": rng.integers(0, 2, size=len(df))}, index=df.index)
    return X, df, posthoc


def test_baseline_returns_finite_scores(data):
    X, _, _ = data
    result = run_kmeans_baseline(X, CFG, features_used=["f0", "f1", "f2", "f3"])
    row = result["row"]
    assert list(row) == RESULTS_COLUMNS
    assert row["algorithm"] == "kmeans" and row["stage"] == "baseline"
    assert row["n_clusters"] == 5 and row["n_samples"] == len(X)
    assert np.isfinite(row["silhouette"]) and np.isfinite(row["davies_bouldin"])
    assert row["extra_metric_name"] == "inertia" and np.isfinite(row["extra_metric_value"])
    assert len(result["labels"]) == len(X)


def test_baseline_is_reproducible(data):
    X, _, _ = data
    a = run_kmeans_baseline(X, CFG)["labels"]
    b = run_kmeans_baseline(X, CFG)["labels"]
    assert np.array_equal(a, b)


def test_profile_clusters_one_row_per_cluster(data, tmp_path):
    X, df, _ = data
    labels = run_kmeans_baseline(X, CFG)["labels"]
    profile = profile_clusters(df, labels, "kmeans_baseline", numeric=["f0", "f1", "f2", "f3"],
                               categorical=["cat"], output_dir=tmp_path)
    assert len(profile) == np.unique(labels).size == 5
    assert profile["size"].sum() == len(df)
    assert profile["share"].sum() == pytest.approx(1.0)
    assert {"f0", "cat", "cat_share"} <= set(profile.columns)
    assert (tmp_path / "cluster_profiles_kmeans_baseline.csv").exists()


def test_posthoc_file_has_note(data, tmp_path):
    X, _, posthoc = data
    labels = run_kmeans_baseline(X, CFG)["labels"]
    table = save_posthoc_cancel_rate(labels, posthoc, "kmeans_baseline", output_dir=tmp_path)
    assert len(table) == 5 and table["n_bookings"].sum() == len(posthoc)
    assert (table["note"] == POSTHOC_NOTE).all()
    assert table["cancel_rate"].between(0, 1).all()
    assert (tmp_path / "posthoc_cancel_rate_kmeans_baseline.csv").exists()


def test_plot_pca_2d_writes_png(data, tmp_path):
    X, _, _ = data
    labels = run_kmeans_baseline(X, CFG)["labels"]
    path = plot_pca_2d(X, labels, tmp_path / "pca.png", sample=400, seed=42, title="test")
    assert path.exists() and path.stat().st_size > 0
