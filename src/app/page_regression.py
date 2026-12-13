"""Regression page (stub): shows the ADR model results table.

Every page in the app exposes one function, render(). app.py imports it and
calls it when the user picks "Regression" in the sidebar.

The page only READS results from outputs/. No training happens here, so the
app opens fast and never retrains a model on startup.

Quick preview on its own (from the repo root):
    streamlit run src/app/page_regression.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

# Helps run the code from anywhere in the repo, not just the root. 
ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "outputs" / "regression" / "results_regression.csv"

# Lower is better for errors, higher is better for R²
METRIC_COLS = ["MAE", "MSE", "RMSE", "R2"]


@st.cache_data
def load_results(path: Path) -> pd.DataFrame:
    """Read the results CSV once and cache it.

    Streamlit reruns the whole script on every click, so caching stops
    the file from being re-read each time.
    """
    return pd.read_csv(path)


def render():
    """Draw the regression page."""
    st.header("Regression: Predicting ADR (Average Daily Rate)")
    st.caption("5-fold cross-validation on the training set. "
               "Target trained as log1p(ADR); errors shown in normal ADR units.")

    # 1. If the models haven't been run yet, show a hint instead of crashing
    if not RESULTS_PATH.exists():
        st.warning("No results yet. Run the regression scripts first, e.g.\n\n"
                   "`python -m src.regression.regression_models`")
        return

    df = load_results(RESULTS_PATH)

    # 2. Let the user filter by stage (Baseline / Tuned), both shown by default
    stages = sorted(df["Stage"].dropna().unique())
    picked = st.multiselect("Stage", stages, default=stages)
    view = df[df["Stage"].isin(picked)]

    # 3. Show the table, rounded so it's readable
    #    (the raw CSV has 10+ decimals per value)
    st.dataframe(view.round({c: 3 for c in METRIC_COLS}),
                 hide_index=True, use_container_width=True)

    # 4. Quick hint for reading the table
    st.markdown("**Lower MAE / RMSE = better. Higher R² = better** "
                "(R² = share of ADR variation the model explains).")


# Lets this page run alone with `streamlit run` before app.py is ready
if __name__ == "__main__":
    render()