"""Classification page: model comparison, Optuna tuning, PCA analysis, and single-booking inference.

app.py imports render() and calls it when the user picks "Classification (IsCanceled)".
Reads saved results from outputs/results_classification.csv and outputs/classification/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_CSV = ROOT / "outputs" / "results_classification.csv"
CLS_DIR = ROOT / "outputs" / "classification"
ARTIFACT_PATH = ROOT / "artifacts" / "classification_best.joblib"


@st.cache_data
def _read_csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _tab_comparison() -> None:
    st.subheader("Classification Models — Baseline vs. Tuned (5-Fold Stratified CV)")
    df = _read_csv(RESULTS_CSV)
    if df is None:
        st.warning("`outputs/results_classification.csv` not found.")
        return

    st.dataframe(df, hide_index=True, use_container_width=True)

    # Highlight best tuned by CV F1
    tuned = df[df["stage"] == "tuned"]
    if not tuned.empty and "cv_f1" in tuned.columns:
        best = tuned.sort_values(["cv_f1", "cv_roc_auc"], ascending=False).iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best Tuned Model", str(best["model"]))
        c2.metric("CV F1-Score", f"{best['cv_f1']:.4f}")
        c3.metric("CV ROC-AUC", f"{best['cv_roc_auc']:.4f}")
        c4.metric("CV Accuracy", f"{best['cv_accuracy']:.4f}")

    final_info = _read_json(CLS_DIR / "final_model.json")
    if final_info is not None:
        st.subheader("Final Held-Out Test Evaluation")
        st.json(final_info.get("test", final_info))
        c1, c2 = st.columns(2)
        cm = CLS_DIR / "final_confusion_matrix.png"
        roc = CLS_DIR / "final_roc_pr_curves.png"
        if cm.exists():
            c1.image(str(cm), caption="Final Test Confusion Matrix", use_container_width=True)
        if roc.exists():
            c2.image(str(roc), caption="Final Test ROC & Precision-Recall Curves", use_container_width=True)


def _tab_tuning() -> None:
    st.subheader("Optuna Hyperparameter Tuning (Random Forest & XGBoost)")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Random Forest")
        rf_json = _read_json(CLS_DIR / "random_forest_tuning.json")
        if rf_json:
            st.json(rf_json)
        rf_img = CLS_DIR / "rf_optuna_history.png"
        if rf_img.exists():
            st.image(str(rf_img), caption="Random Forest Optuna History", use_container_width=True)
        rf_trials = _read_csv(CLS_DIR / "random_forest_optuna_trials.csv")
        if rf_trials is not None:
            with st.expander("Random Forest Trials CSV"):
                st.dataframe(rf_trials, hide_index=True, use_container_width=True)

    with c2:
        st.markdown("#### XGBoost")
        xgb_json = _read_json(CLS_DIR / "xgboost_tuning.json")
        if xgb_json:
            st.json(xgb_json)
        xgb_img = CLS_DIR / "xgb_optuna_history.png"
        if xgb_img.exists():
            st.image(str(xgb_img), caption="XGBoost Optuna History", use_container_width=True)
        xgb_trials = _read_csv(CLS_DIR / "xgboost_optuna_trials.csv")
        if xgb_trials is not None:
            with st.expander("XGBoost Trials CSV"):
                st.dataframe(xgb_trials, hide_index=True, use_container_width=True)


def _tab_pca_lda() -> None:
    st.subheader("PCA & Dimensionality Reduction Analysis")
    pca_csv = _read_csv(CLS_DIR / "pca_comparison.csv")
    if pca_csv is not None:
        st.dataframe(pca_csv, hide_index=True, use_container_width=True)

    pca_info = _read_json(CLS_DIR / "pca_components.json")
    if pca_info:
        with st.expander("PCA Component Breakdown (`pca_components.json`)"):
            st.json(pca_info)

    c1, c2 = st.columns(2)
    ev_img = CLS_DIR / "pca_explained_variance.png"
    cmp_img = CLS_DIR / "pca_comparison.png"
    if ev_img.exists():
        c1.image(str(ev_img), caption="PCA Cumulative Explained Variance", use_container_width=True)
    if cmp_img.exists():
        c2.image(str(cmp_img), caption="Original vs. PCA Comparison", use_container_width=True)


def _tab_predict() -> None:
    st.subheader("Predict Cancellation for a Single Booking Sample")
    st.caption("Enter one booking below (no CSV upload required). Calls `predict_cancel(booking)` using the saved pipeline.")

    try:
        from src.inference.predict_classification import predict_cancel
    except ModuleNotFoundError:
        predict_cancel = None

    if predict_cancel is None or not ARTIFACT_PATH.exists():
        st.warning(
            "Saved classification inference pipeline (`src/inference/predict_classification.py` and "
            "`artifacts/classification_best.joblib`) is not available locally yet. "
            "Pair 2's inference/preprocessing modules are needed to run live cancellation predictions."
        )
        return

    with st.form("cancel_predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            lead_time = st.number_input("Lead Time (days)", 0, 700, 45)
            weekend_nights = st.number_input("Weekend Nights", 0, 14, 1)
            week_nights = st.number_input("Week Nights", 0, 30, 2)
            adults = st.number_input("Adults", 1, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 5, 0)
        with c2:
            meal = st.selectbox("Meal", ["BB", "HB", "FB", "SC", "Undefined"])
            country = st.text_input("Country", "PRT")
            segment = st.selectbox("Market Segment", ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary"])
            channel = st.selectbox("Distribution Channel", ["TA/TO", "Direct", "Corporate", "GDS"])
            room = st.selectbox("Reserved Room Type", ["A", "B", "C", "D", "E", "F", "G", "P"])
            deposit = st.selectbox("Deposit Type", ["No Deposit", "Non Refund", "Refundable"])
        with c3:
            customer = st.selectbox("Customer Type", ["Transient", "Transient-Party", "Contract", "Group"])
            repeated = st.checkbox("Repeated Guest")
            prev_cancel = st.number_input("Previous Cancellations", 0, 30, 0)
            prev_ok = st.number_input("Previous Bookings Not Canceled", 0, 80, 0)
            parking = st.number_input("Car Parking Spaces", 0, 3, 0)
            requests = st.number_input("Special Requests", 0, 5, 0)

        submitted = st.form_submit_button("Predict Cancellation", type="primary")

    if submitted:
        booking = {
            "LeadTime": lead_time,
            "StaysInWeekendNights": weekend_nights,
            "StaysInWeekNights": week_nights,
            "Adults": adults,
            "Children": children,
            "Babies": babies,
            "Meal": meal,
            "Country": country,
            "MarketSegment": segment,
            "DistributionChannel": channel,
            "IsRepeatedGuest": int(repeated),
            "PreviousCancellations": prev_cancel,
            "PreviousBookingsNotCanceled": prev_ok,
            "ReservedRoomType": room,
            "DepositType": deposit,
            "CustomerType": customer,
            "RequiredCarParkingSpaces": parking,
            "TotalOfSpecialRequests": requests,
        }
        label, prob = predict_cancel(booking)
        if int(label) == 1:
            st.error(f"**Prediction: Likely to Cancel (`IsCanceled = 1`)** — Probability: **{prob:.1%}**")
        else:
            st.success(f"**Prediction: Likely to Honor Booking (`IsCanceled = 0`)** — Cancellation Probability: **{prob:.1%}**")


def render() -> None:
    st.header("❌ Task B — Booking Cancellation Classification (`IsCanceled`)")
    st.caption("City Hotel (`H2.csv`) · 5-Fold Stratified Cross-Validation · Booking-Time Features")

    t1, t2, t3, t4 = st.tabs(
        [
            "📊 Model Comparison",
            "🎛️ Optuna Tuning",
            "📉 PCA & Dimensionality",
            "🎯 Single-Booking Prediction",
        ]
    )
    with t1:
        _tab_comparison()
    with t2:
        _tab_tuning()
    with t3:
        _tab_pca_lda()
    with t4:
        _tab_predict()


if __name__ == "__main__":
    render()
