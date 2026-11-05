"""Gaussian Mixture Model (GMM) baseline tests (synthetic make_blobs data only)."""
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

from src.clustering.gmm_model import run_gmm_baseline  # noqa: E402
from src.clustering.kmeans_model import profile_clusters, save_posthoc_cancel_rate  # noqa: E402
from src.clustering.plots import plot_pca_2d  # noqa: E402
from src.evaluation.clustering_metrics import RESULTS_COLUMNS  # noqa: E402

CFG = {
    "clustering": {
        "seed": 42,
        "k_baseline": 5,
        "silhouette_sample": 300,
        "pca_sample": 400,
    }
}


@pytest.fixture(scope="module")
def data():
    blobs_res = make_blobs(n_samples=600, centers=5, n_features=4, random_state=42)
    X = np.asarray(blobs_res[0])
    rng = np.random.default_rng(42)
    df = pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"])
    df["cat"] = rng.choice(["A", "B", "C"], size=len(df))
    posthoc = pd.DataFrame({"IsCanceled": rng.integers(0, 2, size=len(df))}, index=df.index)
    return X, df, posthoc


def test_baseline_returns_finite_scores(data):
    X, _, _ = data
    result = run_gmm_baseline(X, CFG, features_used=["f0", "f1", "f2", "f3"])
    row = result["row"]
    assert list(row) == RESULTS_COLUMNS
    assert row["algorithm"] == "gmm" and row["stage"] == "baseline"
    assert row["n_clusters"] == 5 and row["n_samples"] == len(X)
    assert np.isfinite(row["silhouette"]) and np.isfinite(row["davies_bouldin"])
    assert row["extra_metric_name"] == "bic" and np.isfinite(row["extra_metric_value"])
    assert len(result["labels"]) == len(X)


def test_baseline_is_reproducible(data):
    X, _, _ = data
    a = run_gmm_baseline(X, CFG)["labels"]
    b = run_gmm_baseline(X, CFG)["labels"]
    assert np.array_equal(a, b)


def test_gmm_profile_and_posthoc(data, tmp_path):
    X, df, posthoc = data
    labels = run_gmm_baseline(X, CFG)["labels"]
    profile = profile_clusters(
        df, labels, "gmm_baseline", numeric=["f0", "f1", "f2", "f3"],
        categorical=["cat"], output_dir=tmp_path
    )
    assert len(profile) == np.unique(labels).size == 5
    assert profile["size"].sum() == len(df)

    table = save_posthoc_cancel_rate(labels, posthoc, "gmm_baseline", output_dir=tmp_path)
    assert len(table) == 5
    assert (table["note"] == "post-hoc check only, not used for any decision").all()

    fig_path = plot_pca_2d(X, labels, tmp_path / "pca_gmm.png", sample=300, seed=42, title="GMM PCA")
    assert fig_path.exists() and fig_path.stat().st_size > 0
