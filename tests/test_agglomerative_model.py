"""Agglomerative clustering baseline tests (synthetic make_blobs data only)."""
import json
import sys
from pathlib import Path

# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd 
# pyrefly: ignore[missing-import]
import pytest
from sklearn.datasets import make_blobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.clustering.agglomerative_model import (  # noqa: E402
    assign_all_rows,
    run_agglomerative_baseline,
    sample_indices,
)
from src.clustering.kmeans_model import profile_clusters, save_posthoc_cancel_rate  # noqa: E402
from src.clustering.plots import plot_pca_2d  # noqa: E402
from src.evaluation.clustering_metrics import RESULTS_COLUMNS  # noqa: E402

CFG = {
    "clustering": {
        "seed": 42,
        "k_baseline": 4,
        "silhouette_sample": 200,
        "pca_sample": 300,
        "agglomerative": {
            "sample_size": 250,
        },
    }
}


@pytest.fixture(scope="module")
def data():
    blobs_res = make_blobs(n_samples=500, centers=4, n_features=4, random_state=42)
    X = np.asarray(blobs_res[0])
    rng = np.random.default_rng(42)
    df = pd.DataFrame(X, columns=["f0", "f1", "f2", "f3"])
    df["cat"] = rng.choice(["X", "Y"], size=len(df))
    posthoc = pd.DataFrame({"IsCanceled": rng.integers(0, 2, size=len(df))}, index=df.index)
    return X, df, posthoc


def test_baseline_returns_finite_scores_and_saves_index(data, tmp_path):
    X, _, _ = data
    result = run_agglomerative_baseline(
        X, CFG, features_used=["f0", "f1", "f2", "f3"], output_dir=tmp_path
    )
    row = result["row"]
    assert list(row) == RESULTS_COLUMNS
    assert row["algorithm"] == "agglomerative" and row["stage"] == "baseline"
    assert row["n_clusters"] == 4 and row["n_samples"] == len(X)
    assert np.isfinite(row["silhouette"]) and np.isfinite(row["davies_bouldin"])
    assert len(result["labels"]) == len(X)
    assert len(result["sample_idx"]) == 250

    params = json.loads(row["params"])
    assert params["scored_on"] == "sample"
    assert params["sample_size"] == 250

    saved_idx = pd.read_csv(tmp_path / "agglomerative_sample_idx.csv")
    assert len(saved_idx) == 250
    assert np.array_equal(saved_idx["sample_idx"].to_numpy(), result["sample_idx"])


def test_assign_all_rows_preserves_sample_labels():
    X = np.array([
        [0.0, 0.0],
        [0.1, 0.1],
        [10.0, 10.0],
        [10.1, 10.1],
        [0.05, 0.05],  # un-sampled point close to (0,0)
        [9.9, 10.0],   # un-sampled point close to (10,10)
    ])
    sample_idx = np.array([0, 1, 2, 3])
    sample_labels = np.array([0, 0, 1, 1])

    all_labels = assign_all_rows(X, sample_idx, sample_labels)
    assert len(all_labels) == 6
    # exact sample preservation
    assert np.array_equal(all_labels[sample_idx], sample_labels)
    # nearest centroid assignments
    assert all_labels[4] == 0
    assert all_labels[5] == 1


def test_baseline_is_reproducible(data, tmp_path):
    X, _, _ = data
    a = run_agglomerative_baseline(X, CFG, output_dir=tmp_path / "a")
    b = run_agglomerative_baseline(X, CFG, output_dir=tmp_path / "b")
    assert np.array_equal(a["sample_idx"], b["sample_idx"])
    assert np.array_equal(a["labels"], b["labels"])


def test_agglomerative_profile_and_posthoc(data, tmp_path):
    X, df, posthoc = data
    result = run_agglomerative_baseline(X, CFG, output_dir=tmp_path)
    labels = result["labels"]

    profile = profile_clusters(
        df, labels, "agglomerative_baseline",
        numeric=["f0", "f1", "f2", "f3"], categorical=["cat"],
        output_dir=tmp_path
    )
    assert len(profile) == 4
    assert profile["size"].sum() == len(df)

    table = save_posthoc_cancel_rate(labels, posthoc, "agglomerative_baseline", output_dir=tmp_path)
    assert len(table) == 4
    assert (table["note"] == "post-hoc check only, not used for any decision").all()

    fig_path = plot_pca_2d(X, labels, tmp_path / "pca_agg.png", sample=200, seed=42, title="Agglomerative PCA")
    assert fig_path.exists() and fig_path.stat().st_size > 0
