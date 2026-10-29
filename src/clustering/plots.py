"""Clustering figures (matplotlib only; every figure is saved as PNG, never shown)."""
from __future__ import annotations

from pathlib import Path

# pyrefly: ignore[missing-import]
import matplotlib

matplotlib.use("Agg")  # headless backend: save files, never open windows
# pyrefly: ignore[missing-import]
import matplotlib.pyplot as plt  # noqa: E402
# pyrefly: ignore[missing-import]
import numpy as np  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from src.evaluation.clustering_metrics import as_dense, resolve_path  # noqa: E402


def _save(fig, path) -> Path:
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_pca_2d(X, labels, path, sample: int, seed: int, title: str) -> Path:
    """Scatter of a random row sample projected on the first two principal components.

    ``sample`` rows are drawn without replacement with ``seed``; PCA
    (``n_components=2, random_state=seed``) is fitted on that sample, and each
    axis label shows the explained-variance ratio of its component. Points are
    coloured by cluster label. Works for any algorithm's labels.
    """
    X = as_dense(X)
    labels = np.asarray(labels)
    if len(labels) != X.shape[0]:
        raise ValueError(f"labels ({len(labels)}) and X ({X.shape[0]}) are not aligned")
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = np.sort(rng.choice(n, size=min(int(sample), n), replace=False))

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X[idx])
    sub_labels = labels[idx]
    ratio = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(8, 6))
    clusters = np.unique(sub_labels)
    cmap = plt.get_cmap("tab10" if clusters.size <= 10 else "tab20")
    for i, cluster in enumerate(clusters):
        mask = sub_labels == cluster
        ax.scatter(coords[mask, 0], coords[mask, 1], s=6, alpha=0.5,
                   color=cmap(i % cmap.N), label=f"cluster {cluster} (n={mask.sum()})")
    ax.set_xlabel(f"PC1 ({ratio[0]:.1%} explained variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.1%} explained variance)")
    ax.set_title(f"{title}\nPCA of {len(idx):,} sampled rows (seed {seed})")
    ax.legend(markerscale=3, fontsize=8, loc="best", frameon=True)
    ax.grid(alpha=0.3)
    return _save(fig, path)
