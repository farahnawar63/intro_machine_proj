
"""Dataset page: displays basic information about the hotel dataset."""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "H2.csv"

@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """Load the dataset and cache it."""
    return pd.read_csv(path)

def render():
    """Draw the dataset page."""

    st.header("Dataset Overview")
    st.caption("City Hotel dataset (H2.csv)")

    if not DATA_PATH.exists():
        st.error("Dataset file not found: data/H2.csv")
        return

    df = load_data(DATA_PATH)

    # Dataset size
    col1, col2 = st.columns(2)
    col1.metric("Number of Rows", f"{df.shape[0]:,}")
    col2.metric("Number of Columns", df.shape[1])

    # Missing values
    st.subheader("Missing Values")
    missing = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": df.isna().sum().values,
        "Missing Percentage": (
            df.isna().mean().values * 100
        ).round(2)
    })

    st.dataframe(missing, hide_index=True, use_container_width=True)

    # Descriptive statistics
    st.subheader("Descriptive Statistics")
    st.dataframe(
        df.describe().T.round(2),
        use_container_width=True
    )

if __name__ == "__main__":
    render()