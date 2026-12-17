"""CSE382 — End-to-End City Hotel Machine Learning Application (Streamlit).

Launch via CLI:
    python main.py app
or directly:
    python -m streamlit run app.py

Architecture:
- Single unified shell (`app.py`) with sidebar navigation.
- Each pair's page lives under `src/app/` exposing `render()`:
    * Pair 1: `src/app/page_dataset.py`, `src/app/page_regression.py`
    * Pair 2: `src/app/page_classification.py`
    * Pair 3: `src/app/page_clustering.py`
- No model training runs at startup; inference loads saved `.joblib` artifacts
  and accepts single-booking sample inputs directly in the UI (no CSV required).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="CSE382 — City Hotel Booking ML",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_home() -> None:
    st.title("🏨 City Hotel Booking Demand — End-to-End ML System")
    st.caption("CSE382 Introduction to Machine Learning · Dataset: City Hotel (`data/H2.csv`, 79,330 bookings)")

    st.markdown(
        """
        This unified application brings together all three machine learning tasks built on the
        **City Hotel (H2)** booking dataset at the **booking-time prediction point** (no outcome or
        post-booking leakage):
        - **Task A — Regression (`ADR`)**: Predicts Average Daily Rate (€/$) using Ridge, Random Forest, and XGBoost.
        - **Task B — Classification (`IsCanceled`)**: Predicts booking cancellation probability using Logistic Regression, Random Forest, XGBoost, and PCA/LDA.
        - **Task C — Clustering (Customer Segmentation)**: Unsupervised guest segmentation using K-Means, GMM, Agglomerative, and HDBSCAN.

        *All live prediction forms accept a **single booking sample** directly in the UI (no CSV upload required).*
        """
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("💰 Task A: Regression")
        reg_csv = ROOT / "outputs" / "regression" / "results_regression.csv"
        if reg_csv.exists():
            df_reg = pd.read_csv(reg_csv)
            st.metric("Experiments Logged", len(df_reg))
            st.success("Page & Single-Sample ADR Inference Ready")
        else:
            st.info("Awaiting regression results CSV.")

    with c2:
        st.subheader("❌ Task B: Classification")
        cls_csv = ROOT / "outputs" / "results_classification.csv"
        if cls_csv.exists():
            df_cls = pd.read_csv(cls_csv)
            st.metric("Experiments Logged", len(df_cls))
            has_art = (ROOT / "artifacts" / "classification_best.joblib").exists()
            if has_art:
                st.success("Page & Single-Sample Cancellation Inference Ready")
            else:
                st.warning("Results & PCA ready; awaiting `classification_best.joblib` for live form.")
        else:
            st.info("Awaiting classification results.")

    with c3:
        st.subheader("🧩 Task C: Clustering")
        cl_csv = ROOT / "outputs" / "clustering" / "comparison_clustering.csv"
        if cl_csv.exists():
            df_cl = pd.read_csv(cl_csv)
            st.metric("Algorithms Compared", len(df_cl))
            st.success("Page, Plots & Single-Sample Segmenter Ready")
        else:
            st.info("Awaiting clustering comparison CSV.")

    st.divider()
    st.subheader("Local Artifact Status (Inference Without Retraining)")
    art_checks = [
        ("Regression Best Pipeline (XGBoost)", ROOT / "artifacts" / "xgboost_tuned.joblib"),
        ("Classification Best Pipeline", ROOT / "artifacts" / "classification_best.joblib"),
        ("Clustering Preprocessor", ROOT / "artifacts" / "clustering" / "clustering_preprocessor.joblib"),
        ("Clustering Best Model (K-Means)", ROOT / "artifacts" / "clustering" / "kmeans_best.joblib"),
    ]
    rows = [
        {
            "Artifact": name,
            "Path": str(p.relative_to(ROOT)),
            "Status": "✅ Available" if p.exists() else "⚠️ Not generated yet",
        }
        for name, p in art_checks
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _load_page(module_path: str) -> None:
    try:
        mod = importlib.import_module(module_path)
        mod.render()
    except Exception as exc:  # pragma: no cover - defensive UI error boundary
        st.error(f"Error rendering `{module_path}`: {exc}")


PAGES = {
    "🏠 Home": lambda: _render_home(),
    "📊 Dataset & EDA": lambda: _load_page("src.app.page_dataset"),
    "💰 Regression (ADR)": lambda: _load_page("src.app.page_regression"),
    "❌ Classification (IsCanceled)": lambda: _load_page("src.app.page_classification"),
    "🧩 Clustering (Segmentation)": lambda: _load_page("src.app.page_clustering"),
}


def main() -> None:
    st.sidebar.title("🏨 CSE382 Navigation")
    choice = st.sidebar.radio("Select a section", list(PAGES.keys()))
    st.sidebar.divider()
    st.sidebar.caption(
        "Pair 1: Farida & Sarah (Regression)\n\n"
        "Pair 2: Farah & Habiba (Classification)\n\n"
        "Pair 3: Mariam & Omar (Clustering & App)"
    )
    PAGES[choice]()


if __name__ == "__main__":
    main()
