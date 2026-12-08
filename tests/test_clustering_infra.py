"""Shared clustering infrastructure tests (synthetic make_blobs data only)."""
import json
import sys
import types
from pathlib import Path

# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore[missing-import]
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.clustering_metrics import (  # noqa: E402
    RESULTS_COLUMNS,
    append_results,
    internal_scores,
    results_row,
)
from src.tuning.clustering_search import grid_search  # noqa: E402
import main as cli  # noqa: E402

SEED = 42
EXPECTED_SCHEMA = [
    "algorithm", "stage", "n_clusters", "params", "silhouette", "davies_bouldin",
    "extra_metric_name", "extra_metric_value", "fit_seconds", "n_samples", "features_used",
]


@pytest.fixture(scope="module")
def blobs():
    blobs_res = make_blobs(n_samples=600, centers=4, n_features=5, cluster_std=0.8, random_state=SEED)
    return np.asarray(blobs_res[0])


def _row(stage="baseline", k=3, silhouette=0.5):
    return results_row("kmeans", stage, k, {"k": k}, {"silhouette": silhouette, "davies_bouldin": 0.7},
                       0.01, 600, ["a", "b"], extra_name="inertia", extra_value=12.0)


def test_results_row_has_exact_schema():
    row = _row()
    assert list(row.keys()) == EXPECTED_SCHEMA == RESULTS_COLUMNS
    assert row["params"] == json.dumps({"k": 3})
    assert row["features_used"] == "a;b"


def test_append_results_does_not_duplicate(tmp_path):
    path = tmp_path / "results_clustering.csv"
    append_results([_row(k=3), _row(k=4)], path)
    table = append_results([_row(k=3, silhouette=0.9), _row(stage="optimized", k=3)], path)
    assert list(table.columns) == EXPECTED_SCHEMA
    assert len(table) == 3
    assert not table.duplicated(subset=["algorithm", "stage", "n_clusters", "params"]).any()
    # the re-run of (kmeans, baseline, 3, {"k": 3}) replaced the old row
    on_disk = pd.read_csv(path)
    rerun = on_disk[(on_disk["stage"] == "baseline") & (on_disk["n_clusters"] == 3)]
    assert len(rerun) == 1 and rerun["silhouette"].iloc[0] == pytest.approx(0.9)


def test_internal_scores_nan_for_single_cluster(blobs):
    scores = internal_scores(blobs, np.zeros(len(blobs), dtype=int), seed=SEED, sample_size=200)
    assert np.isnan(scores["silhouette"]) and np.isnan(scores["davies_bouldin"])


def test_grid_search_one_trial_per_combination_and_best_by_rule(blobs, tmp_path):
    grid = {"k": [2, 3, 4, 5, 6], "n_init": [1, 3]}

    def fit_fn(params):
        model = KMeans(n_clusters=params["k"], n_init=params["n_init"], random_state=SEED)
        return model, model.fit_predict(blobs)

    trials, best = grid_search(
        fit_fn, grid, blobs, seed=SEED, sample_size=300,
        selection={"primary": "silhouette", "secondary": "davies_bouldin"},
        algorithm="kmeans", extra_fn=lambda m, X: {"inertia": m.inertia_}, output_dir=tmp_path,
    )
    assert len(trials) == 10
    assert set(map(tuple, trials[["k", "n_init"]].to_numpy())) == {(k, n) for k in grid["k"] for n in grid["n_init"]}
    # best = max silhouette, ties broken by min Davies-Bouldin
    expected = trials.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).iloc[0]
    assert best["params"] == {"k": int(expected["k"]), "n_init": int(expected["n_init"])}
    assert trials.iloc[0]["rank"] == 1 and trials["silhouette"].iloc[0] == trials["silhouette"].max()
    assert best["n_clusters"] == 4  # the blobs have 4 centres
    assert "inertia" in trials.columns
    assert (tmp_path / "tuning_kmeans.csv").exists()
    saved = json.loads((tmp_path / "best_config_kmeans.json").read_text())
    assert saved["params"] == best["params"] and saved["n_trials"] == 10


def test_grid_search_secondary_breaks_primary_tie(blobs, tmp_path):
    """Equal silhouette -> lower Davies-Bouldin wins (labels are injected to force the tie)."""
    labels_a = np.repeat([0, 1], len(blobs) // 2)
    labels_b = labels_a.copy()
    import src.tuning.clustering_search as cs

    fake = {0: {"silhouette": 0.5, "davies_bouldin": 0.9}, 1: {"silhouette": 0.5, "davies_bouldin": 0.4}}
    original = cs.internal_scores
    calls = iter([0, 1])
    cs.internal_scores = lambda X, labels, seed, sample_size: fake[next(calls)]
    try:
        _, best = grid_search(lambda p: (None, labels_a if p["opt"] == "a" else labels_b),
                              {"opt": ["a", "b"]}, blobs, SEED, 100, None, "tie", output_dir=tmp_path)
    finally:
        cs.internal_scores = original
    assert best["params"] == {"opt": "b"}


def test_cluster_command_end_to_end_with_stub_contract(tmp_path, monkeypatch):
    """Runs `main.py cluster` with a TEST-ONLY stub of Mariam's contract (make_blobs, passthrough)."""
    from sklearn.compose import ColumnTransformer

    blobs_res = make_blobs(n_samples=500, centers=3, n_features=3, random_state=SEED)
    X = np.asarray(blobs_res[0])
    df = pd.DataFrame(X, columns=["n0", "n1", "n2"])
    df["c0"] = np.where(X[:, 0] > 0, "x", "y")
    posthoc = pd.DataFrame({"IsCanceled": np.arange(len(df)) % 2}, index=df.index)

    features = types.ModuleType("src.features.clustering_features")
    features.get_cluster_features = lambda: {"numeric": ["n0", "n1", "n2"], "categorical": ["c0"]}
    prep = types.ModuleType("src.preprocessing.clustering_preprocessing")
    prep.load_clustering_frame = lambda: (df, {"rows_before": 500, "rows_after": 500,
                                               "thresholds": {}, "posthoc": posthoc})
    prep.build_clustering_preprocessor = lambda: ColumnTransformer([("num", "passthrough", ["n0", "n1", "n2"])])
    prep.save_preprocessor = lambda p, path: Path(path).write_text("stub")
    monkeypatch.setitem(sys.modules, features.__name__, features)
    monkeypatch.setitem(sys.modules, prep.__name__, prep)

    cfg = {"clustering": {"seed": SEED, "k_baseline": 3, "silhouette_sample": 300, "pca_sample": 300,
                          "output_dir": str(tmp_path / "out"), "artifact_dir": str(tmp_path / "art")}}
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(json.dumps(cfg))  # JSON is valid YAML

    assert cli.main(["--config", str(cfg_path), "cluster", "--algorithm", "kmeans"]) == 0
    out = tmp_path / "out"
    results = pd.read_csv(out / "results_clustering.csv")
    assert list(results.columns) == EXPECTED_SCHEMA and len(results) == 1
    assert results.loc[0, "features_used"] == "n0;n1;n2;c0"
    for name in ["kmeans/cluster_profiles_kmeans_baseline.csv", "kmeans/posthoc_cancel_rate_kmeans_baseline.csv",
                 "figures/kmeans/pca_kmeans_baseline.png"]:
        assert (out / name).exists(), name
    assert (tmp_path / "art" / "clustering_preprocessor.joblib").exists()
    # re-running does not duplicate the results row
    assert cli.main(["--config", str(cfg_path), "cluster", "--algorithm", "kmeans"]) == 0
    assert len(pd.read_csv(out / "results_clustering.csv")) == 1
