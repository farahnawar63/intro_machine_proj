"""Clustering page: model comparison, hyperparameter tuning, profiles, PCA plots, and live segmenter.

app.py imports render() and calls it when the user picks "Clustering (Segmentation)".
Reads saved CSVs/PNGs from outputs/clustering/ and saved joblib artifacts from
artifacts/clustering/ — no model retraining occurs at startup.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import pairwise_distances_argmin
from sklearn.neighbors import KNeighborsClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLUST_OUT = ROOT / "outputs" / "clustering"
CLUST_FIG = CLUST_OUT / "figures"
CLUST_ART = ROOT / "artifacts" / "clustering"

ALGORITHMS = ["kmeans", "gmm", "agglomerative", "hdbscan"]
ALGO_LABELS = {
    "kmeans": "K-Means",
    "gmm": "Gaussian Mixture Model (GMM)",
    "agglomerative": "Agglomerative (Hierarchical)",
    "hdbscan": "HDBSCAN (Bonus Density-Based)",
}

# Post-hoc analyst interpretations for the 5 optimized K-Means (k=5) segments
KMEANS_SEGMENT_NAMES = {
    0: "Offline Tour / Party Packages",
    1: "Extended Online Leisure Couples",
    2: "Last-Minute Short Stays",
    3: "Non-Refundable Advance Groups",
    4: "High-Spending Families / Multi-Guest",
}


@st.cache_data
def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


@st.cache_resource
def _load_artifact(path: Path):
    return joblib.load(path) if path.exists() else None


def _tab_comparison() -> None:
    st.subheader("Baseline vs. Optimized Comparison (9 Features · 19 Encoded Dims)")
    st.info(
        "**Selected Model for Full-Data Segmentation: K-Means (`k = 5, n_init = 20`)** — "
        "Achieves the highest full-dataset Silhouette (`0.2151`) and lowest Davies–Bouldin (`1.6250`) "
        "across 100% of bookings (`78,092` rows) with 5 balanced, interpretable segments. "
        "*(HDBSCAN is included as a 4th density-based experiment; its non-noise Silhouette appears higher "
        "only because it discards 35.7%–56.3% of bookings as unclustered noise `-1`.)*"
    )

    comp = _read_csv(CLUST_OUT / "comparison_clustering.csv")
    if comp is not None:
        st.dataframe(comp, hide_index=True, use_container_width=True)
    else:
        st.warning("`outputs/clustering/comparison_clustering.csv` not found.")

    comp_fig = CLUST_FIG / "clustering_comparison.png"
    if comp_fig.exists():
        st.image(str(comp_fig), caption="Baseline vs. Optimized Silhouette (↑) and Davies–Bouldin (↓)", use_container_width=True)

    st.divider()
    st.subheader("Feature Reduction Impact: 12 Features (33 Dims) vs. 9 Features (19 Dims)")
    st.caption(
        "Dropping 3 sparse/redundant categorical columns (`DistributionChannel`, `Meal`, `ReservedRoomType`) "
        "improved Silhouette and Davies–Bouldin across every core algorithm."
    )
    feat_fig = CLUST_FIG / "comparison_12feat_vs_9feat.png"
    if feat_fig.exists():
        st.image(str(feat_fig), use_container_width=True)

    c12 = _read_csv(CLUST_OUT / "comparison_clustering_12feat.csv")
    if c12 is not None:
        with st.expander("View Archived 12-Feature Comparison Table"):
            st.dataframe(c12, hide_index=True, use_container_width=True)


def _tab_tuning() -> None:
    st.subheader("Hyperparameter Grid Search Scoreboards")
    st.caption(
        "Unsupervised selection rule: primary Silhouette (↑) → secondary Davies–Bouldin (↓) → fewer clusters, "
        "with `min_cluster_share >= 0.02` guard to filter degenerate outlier-peeling splits. "
        "`IsCanceled` is never used to tune or select parameters."
    )

    algo = st.selectbox("Select Algorithm", ALGORITHMS, format_func=lambda a: ALGO_LABELS[a], key="tune_algo")
    tuning_df = _read_csv(CLUST_OUT / algo / f"tuning_{algo}.csv")

    if tuning_df is not None:
        st.write(f"**{ALGO_LABELS[algo]}** — `{len(tuning_df)}` hyperparameter trials logged:")
        st.dataframe(tuning_df, hide_index=True, use_container_width=True)
    else:
        st.warning(f"Tuning log not found: `outputs/clustering/{algo}/tuning_{algo}.csv`")

    plot_map = {
        "kmeans": (CLUST_FIG / "kmeans" / "kmeans_k_selection.png", "K-Means Elbow (Inertia), Silhouette & Davies–Bouldin vs. k"),
        "gmm": (CLUST_FIG / "gmm" / "gmm_bic_aic.png", "GMM BIC, AIC & Silhouette across Covariance Types"),
        "agglomerative": (CLUST_FIG / "agglomerative" / "agglomerative_dendrogram.png", "Agglomerative Ward Linkage Dendrogram (n=2,000)"),
    }
    if algo in plot_map:
        fig_path, caption = plot_map[algo]
        if fig_path.exists():
            st.image(str(fig_path), caption=caption, use_container_width=True)


def _tab_profiles_pca() -> None:
    st.subheader("Cluster Profiles (Unscaled Booking Features) & 2D PCA Projections")
    col_a, col_b = st.columns(2)
    with col_a:
        algo = st.selectbox("Algorithm", ALGORITHMS, format_func=lambda a: ALGO_LABELS[a], key="prof_algo")
    with col_b:
        stage = st.radio("Stage", ["optimized", "baseline"], horizontal=True, key="prof_stage")

    prof_df = _read_csv(CLUST_OUT / algo / f"cluster_profiles_{algo}_{stage}.csv")
    if prof_df is not None:
        if algo == "kmeans" and stage == "optimized" and "cluster" in prof_df.columns:
            prof_df = prof_df.copy()
            prof_df.insert(1, "segment_name", prof_df["cluster"].map(KMEANS_SEGMENT_NAMES))
        st.dataframe(prof_df.round(3), hide_index=True, use_container_width=True)
    else:
        st.warning(f"Profile CSV not found for `{algo}_{stage}`.")

    st.markdown("#### Side-by-Side 2D PCA: Baseline vs. Optimized")
    c1, c2 = st.columns(2)
    base_pca = CLUST_FIG / algo / f"pca_{algo}_baseline.png"
    opt_pca = CLUST_FIG / algo / f"pca_{algo}_optimized.png"
    with c1:
        if base_pca.exists():
            st.image(str(base_pca), caption=f"{ALGO_LABELS[algo]} — Baseline", use_container_width=True)
    with c2:
        if opt_pca.exists():
            st.image(str(opt_pca), caption=f"{ALGO_LABELS[algo]} — Optimized", use_container_width=True)


@st.cache_resource
def _load_sample_features():
    """Load and transform the 8,000-row sample once for Agglomerative/HDBSCAN single-row assignment."""
    from src.clustering.agglomerative_model import sample_indices
    from src.preprocessing.clustering_preprocessing import load_clustering_frame

    prep = _load_artifact(CLUST_ART / "clustering_preprocessor.joblib")
    if prep is None:
        return None
    df, _ = load_clustering_frame()
    idx = sample_indices(len(df), 8000, 42)
    return prep.transform(df.iloc[idx])


def _predict_single_row(algo: str, X_new, model) -> int:
    """Predict cluster ID for one transformed row across any of the 4 saved clustering models."""
    if hasattr(model, "predict"):
        return int(model.predict(X_new)[0])

    X_sample = _load_sample_features()
    if X_sample is None:
        raise RuntimeError("Sample features unavailable for non-parametric model assignment.")
    sample_labels = np.asarray(model.labels_, dtype=int)

    if algo == "agglomerative":
        clusters = np.unique(sample_labels)
        centroids = np.vstack([X_sample[sample_labels == c].mean(axis=0) for c in clusters])
        nearest = int(pairwise_distances_argmin(X_new, centroids)[0])
        return int(clusters[nearest])

    if algo == "hdbscan":
        nn = KNeighborsClassifier(n_neighbors=1, metric="euclidean")
        nn.fit(X_sample, sample_labels)
        return int(nn.predict(X_new)[0])

    raise ValueError(f"Unsupported algorithm: {algo}")


def _tab_live_segmenter() -> None:
    st.subheader("Assign a Single Booking Sample to a Customer Segment")
    st.caption(
        "Enter one booking below (no CSV upload needed) and pick any of the 4 saved optimized models. "
        "Uses saved `artifacts/clustering/` files with zero retraining."
    )

    prep = _load_artifact(CLUST_ART / "clustering_preprocessor.joblib")
    algo = st.selectbox(
        "Clustering Algorithm (Optimized Saved Artifact)",
        ALGORITHMS,
        format_func=lambda a: ALGO_LABELS[a],
        key="live_cluster_algo",
    )
    model = _load_artifact(CLUST_ART / f"{algo}_best.joblib")
    if prep is None or model is None:
        st.warning(
            f"Saved artifact `artifacts/clustering/{algo}_best.joblib` or preprocessor not found locally. Run:\n\n"
            f"`python main.py cluster --algorithm {algo} --stage optimized`"
        )
        return

    with st.form("cluster_assign_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            lead_time = st.number_input("Lead Time (days)", min_value=0, max_value=700, value=60)
            adr = st.number_input("ADR (€/$)", min_value=1.0, max_value=500.0, value=110.0)
            total_nights = st.number_input("Total Nights", min_value=1, max_value=30, value=3)
        with c2:
            total_guests = st.number_input("Total Guests", min_value=1, max_value=10, value=2)
            is_repeated = st.selectbox("Repeated Guest?", [0, 1], format_func=lambda x: "Yes" if x else "No")
            has_prev_cancel = st.selectbox("Has Previous Cancellation?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        with c3:
            market_seg = st.selectbox("Market Segment", ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary"])
            deposit = st.selectbox("Deposit Type", ["No Deposit", "Non Refund", "Refundable"])
            cust_type = st.selectbox("Customer Type", ["Transient", "Transient-Party", "Contract", "Group"])

        submitted = st.form_submit_button("Assign Customer Segment", type="primary")

    if submitted:
        row = pd.DataFrame(
            [
                {
                    "LeadTime": float(min(lead_time, 461.0)),
                    "TotalNights": float(total_nights),
                    "TotalGuests": float(total_guests),
                    "ADR": float(min(adr, 228.35)),
                    "HasPreviousCancellation": int(has_prev_cancel),
                    "IsRepeatedGuest": int(is_repeated),
                    "MarketSegment": market_seg,
                    "DepositType": deposit,
                    "CustomerType": cust_type,
                }
            ]
        )
        X_new = prep.transform(row)
        cluster_id = _predict_single_row(algo, X_new, model)
        if cluster_id == -1:
            st.warning(f"**{ALGO_LABELS[algo]}** assigned this booking to **Noise / Outlier (`-1`)**.")
        else:
            seg_label = KMEANS_SEGMENT_NAMES.get(cluster_id) if algo == "kmeans" else None
            suffix = f" — {seg_label}" if seg_label else ""
            st.success(f"**{ALGO_LABELS[algo]}** → Assigned Segment: **Cluster {cluster_id}{suffix}**")

        prof = _read_csv(CLUST_OUT / algo / f"cluster_profiles_{algo}_optimized.csv")
        if prof is not None and "cluster" in prof.columns:
            match = prof[prof["cluster"] == cluster_id].copy()
            if not match.empty:
                if algo == "kmeans":
                    match.insert(1, "segment_name", match["cluster"].map(KMEANS_SEGMENT_NAMES))
                st.markdown("**Typical Profile of This Segment:**")
                st.dataframe(match.round(2), hide_index=True, use_container_width=True)


def render() -> None:
    st.header("🧩 Task C — Unsupervised Customer Segmentation (Clustering)")
    st.caption("City Hotel (`H2.csv`) · 78,092 cleaned bookings · 9 booking-time features (19 encoded dims)")

    t1, t2, t3, t4 = st.tabs(
        [
            "📊 Model Comparison",
            "🎛️ Hyperparameter Tuning",
            "🔍 Cluster Profiles & PCA",
            "🎯 Live Single-Booking Segmenter",
        ]
    )
    with t1:
        _tab_comparison()
    with t2:
        _tab_tuning()
    with t3:
        _tab_profiles_pca()
    with t4:
        _tab_live_segmenter()


if __name__ == "__main__":
    render()
