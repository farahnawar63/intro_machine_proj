from pathlib import Path

# pyrefly: ignore[missing-import]
import joblib
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features.clustering_features import (
    CLUSTER_CATEGORICAL,
    CLUSTER_NUMERIC,
    ENGINEERING_SOURCES,
)

SEED = 42
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "H2.csv"

# Skewed numeric columns that get log1p before scaling.
LOG_COLUMNS = ["LeadTime", "ADR", "TotalNights"]
# Binary 0/1 flags kept on the 0/1 scale (not StandardScaled) so rare 1s do not
# become extreme distance outliers.
BINARY_NUMERIC = ["IsRepeatedGuest", "HasPreviousCancellation"]
# Continuous numeric columns that are only scaled.
PLAIN_NUMERIC = [
    c for c in CLUSTER_NUMERIC if c not in LOG_COLUMNS and c not in BINARY_NUMERIC
]
# Columns clipped at the 99th percentile (both in load_clustering_frame for
# clean profiles and inside the saved ColumnTransformer for inference).
CLIP_COLUMNS = ["ADR", "LeadTime"]
CLIP_QUANTILE = 0.99
CLIP_LOG_COLUMNS = [c for c in LOG_COLUMNS if c in CLIP_COLUMNS]
OTHER_LOG_COLUMNS = [c for c in LOG_COLUMNS if c not in CLIP_COLUMNS]


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Cap each numeric column at its fitted upper quantile (safe for saved inference)."""

    def __init__(self, quantile: float = CLIP_QUANTILE):
        self.quantile = quantile

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.upper_bounds_ = np.nanquantile(arr, self.quantile, axis=0)
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, a_min=None, a_max=self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)

# Read the raw data and clean it.
def _read_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    text_cols = df.select_dtypes(exclude="number").columns
    for col in text_cols:
        df[col] = df[col].str.strip()
    df = df.replace("NULL", np.nan)
    return df

# Load the clustering data and apply preprocessing.
def load_clustering_frame(path=None):
    path = Path(path) if path is not None else DATA_PATH
    raw = _read_raw(path)
    rows_before = len(raw)

    # Exact duplicates are COUNTED, not dropped.
    duplicates_found = int(raw.duplicated().sum())

    df = raw.copy()
    df["Children"] = df["Children"].fillna(0)
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df["HasPreviousCancellation"] = (df["PreviousCancellations"].fillna(0) > 0).astype(int)

    # Remove impossible bookings 
    bad_adr = df["ADR"] <= 0
    zero_guests = df["TotalGuests"] == 0
    removed_adr = int(bad_adr.sum())
    removed_guests = int(zero_guests.sum())
    df = df[~(bad_adr | zero_guests)].reset_index(drop=True)

    # Clip heavy right tails at the 99th percentile of the cleaned data.
    thresholds = {}
    for col in CLIP_COLUMNS:
        cap = float(df[col].quantile(CLIP_QUANTILE))
        thresholds[col] = cap
        df[col] = df[col].clip(upper=cap)

   
    posthoc = df[["IsCanceled"]].copy()

    # Keep ONLY the selected columns
    df = df[CLUSTER_NUMERIC + CLUSTER_CATEGORICAL].copy()
    assert not set(ENGINEERING_SOURCES) & set(df.columns)

    info = {
        "rows_before": rows_before,
        "rows_after": len(df),
        "duplicates_found": duplicates_found,
        "thresholds": thresholds,
        "posthoc": posthoc,
        "duplicates_in_selected_features": int(df.duplicated().sum()),
        "removed_adr_nonpositive": removed_adr,
        "removed_zero_guests": removed_guests,
        "clip_quantile": CLIP_QUANTILE,
    }
    return df, info


def build_clustering_preprocessor() -> ColumnTransformer:
    clip_log_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", PercentileClipper(quantile=CLIP_QUANTILE)),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    log_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    plain_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    binary_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value=0)),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore", min_frequency=0.01, sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("clip_log_num", clip_log_numeric, CLIP_LOG_COLUMNS),
            ("log_num", log_numeric, OTHER_LOG_COLUMNS),
            ("num", plain_numeric, PLAIN_NUMERIC),
            ("bin_num", binary_numeric, BINARY_NUMERIC),
            ("cat", categorical, CLUSTER_CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def save_preprocessor(preprocessor, path) -> None:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
