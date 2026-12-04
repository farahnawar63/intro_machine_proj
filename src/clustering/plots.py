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
from scipy.cluster.hierarchy import dendrogram, linkage  # noqa: E402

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


def plot_k_selection(trials_df, path, title: str = "K-Means Hyperparameter Selection") -> Path:
    """3-panel plot of Inertia (Elbow), Silhouette, and Davies-Bouldin vs. k."""
    df = trials_df.copy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    n_inits = sorted(df["n_init"].unique()) if "n_init" in df.columns else [None]
    best_row = df.iloc[0]  # trials_df is already ranked best-first

    for n_init in n_inits:
        sub = df[df["n_init"] == n_init] if n_init is not None else df
        sub = sub.sort_values("k")
        lbl = f"n_init={n_init}" if n_init is not None else "trials"
        if "inertia" in sub.columns:
            axes[0].plot(sub["k"], sub["inertia"], marker="o", label=lbl)
        axes[1].plot(sub["k"], sub["silhouette"], marker="o", label=lbl)
        axes[2].plot(sub["k"], sub["davies_bouldin"], marker="o", label=lbl)

    best_k = int(best_row["k"])
    for ax in axes:
        ax.axvline(best_k, color="crimson", linestyle="--", alpha=0.6, label=f"best k={best_k}")
        ax.set_xlabel("Number of Clusters (k)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].set_title("Elbow Curve (Inertia vs. k)")
    axes[1].set_ylabel("Silhouette Score (higher is better)")
    axes[1].set_title("Silhouette vs. k")
    axes[2].set_ylabel("Davies-Bouldin Index (lower is better)")
    axes[2].set_title("Davies-Bouldin vs. k")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    return _save(fig, path)


def plot_gmm_information_criteria(
    trials_df, path, title: str = "GMM Hyperparameter Selection (BIC, AIC & Silhouette)"
) -> Path:
    """3-panel plot of BIC, AIC, and Silhouette vs. n_components per covariance_type."""
    df = trials_df.copy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    cov_types = sorted(df["covariance_type"].unique()) if "covariance_type" in df.columns else [None]
    best_row = df.iloc[0]

    for cov in cov_types:
        sub = df[df["covariance_type"] == cov] if cov is not None else df
        sub = sub.sort_values("n_components")
        lbl = str(cov) if cov is not None else "trials"
        if "bic" in sub.columns:
            axes[0].plot(sub["n_components"], sub["bic"], marker="o", label=lbl)
        if "aic" in sub.columns:
            axes[1].plot(sub["n_components"], sub["aic"], marker="o", label=lbl)
        axes[2].plot(sub["n_components"], sub["silhouette"], marker="o", label=lbl)

    best_k = int(best_row["n_components"])
    for ax in axes:
        ax.axvline(best_k, color="crimson", linestyle="--", alpha=0.6)
        ax.set_xlabel("Number of Components (n_components)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, title="covariance_type")

    axes[0].set_ylabel("BIC (lower is better)")
    axes[0].set_title("BIC vs. Components")
    axes[1].set_ylabel("AIC (lower is better)")
    axes[1].set_title("AIC vs. Components")
    axes[2].set_ylabel("Silhouette Score (higher is better)")
    axes[2].set_title(f"Silhouette vs. Components (best k={best_k}, {best_row.get('covariance_type', '')})")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    return _save(fig, path)


def plot_dendrogram(
    X_sub,
    path,
    *,
    p: int = 30,
    title: str = "Agglomerative Hierarchical Clustering — Ward Dendrogram",
) -> Path:
    """Truncated Ward linkage dendrogram on a representative subsample."""
    X_sub = as_dense(X_sub)
    Z = linkage(X_sub, method="ward")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=int(p),
        leaf_rotation=90.0,
        leaf_font_size=8.0,
        show_contracted=True,
        ax=ax,
    )
    ax.set_title(f"{title} (n={X_sub.shape[0]:,}, last {p} merges)")
    ax.set_xlabel("Cluster Size (or Sample Index)")
    ax.set_ylabel("Ward Merge Distance")
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_comparison(
    comparison_df,
    path,
    title: str = "Clustering Models — Baseline vs. Optimized",
) -> Path:
    """Grouped bar chart comparing baseline and optimized Silhouette & Davies-Bouldin."""
    df = comparison_df.copy()
    algos = df["algorithm"].tolist()
    x = np.arange(len(algos))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    b_sil = axes[0].bar(x - width / 2, df["baseline_silhouette"], width, label="Baseline", color="#64748b")
    o_sil = axes[0].bar(x + width / 2, df["optimized_silhouette"], width, label="Optimized", color="#0f5c6e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(algos)
    axes[0].set_ylabel("Silhouette Score (higher is better)")
    axes[0].set_title("Silhouette Comparison")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].bar_label(b_sil, fmt="%.3f", padding=2, fontsize=8)
    axes[0].bar_label(o_sil, fmt="%.3f", padding=2, fontsize=8)

    b_db = axes[1].bar(x - width / 2, df["baseline_davies_bouldin"], width, label="Baseline", color="#94a3b8")
    o_db = axes[1].bar(x + width / 2, df["optimized_davies_bouldin"], width, label="Optimized", color="#d97706")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(algos)
    axes[1].set_ylabel("Davies-Bouldin Index (lower is better)")
    axes[1].set_title("Davies-Bouldin Comparison")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].bar_label(b_db, fmt="%.3f", padding=2, fontsize=8)
    axes[1].bar_label(o_db, fmt="%.3f", padding=2, fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    return _save(fig, path)
