"""Preprocessing for Task C (clustering) on the City Hotel (H2) data.

Public contract (used by the clustering models):
    load_clustering_frame()          -> (df, info)
    build_clustering_preprocessor()  -> UNFITTED sklearn ColumnTransformer
    save_preprocessor(prep, path)    -> None

All row removal happens inside load_clustering_frame(), so labels produced on
X = preprocessor.fit_transform(df) always line up row for row with df.
Clustering is unsupervised, so no train/test split is used and nothing here
depends on an outcome column. IsCanceled is returned only in info["posthoc"]
for display after clustering.
"""
from pathlib import Path

# pyrefly: ignore[missing-import]
import joblib
# pyrefly: ignore[missing-import]
import numpy as np
import pandas as pd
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
LOG_COLUMNS = ["LeadTime", "ADR", "TotalNights", "PreviousCancellations"]
# Numeric columns that are only scaled.
PLAIN_NUMERIC = [c for c in CLUSTER_NUMERIC if c not in LOG_COLUMNS]
# Columns clipped at the 99th percentile inside load_clustering_frame().
CLIP_COLUMNS = ["ADR", "LeadTime"]
CLIP_QUANTILE = 0.99


def _read_raw(path: Path) -> pd.DataFrame:
    # TODO: switch to the shared loader in src/data if another pair adds one.
    df = pd.read_csv(path)
    # Text values are padded with spaces (e.g. "BB       ", "NULL" padded):
    # strip first, otherwise the "NULL" rule does not match.
    text_cols = df.select_dtypes(exclude="number").columns
    for col in text_cols:
        df[col] = df[col].str.strip()
    df = df.replace("NULL", np.nan)
    return df


def load_clustering_frame(path=None):
    """Load, clean and reduce H2 to the clustering feature frame.

    Returns (df, info). df holds only the selected feature columns (original
    names plus TotalNights and TotalGuests), index reset, row order preserved.
    """
    path = Path(path) if path is not None else DATA_PATH
    raw = _read_raw(path)
    rows_before = len(raw)

    # Exact duplicates are COUNTED, not dropped (no shared rule says otherwise).
    duplicates_found = int(raw.duplicated().sum())

    df = raw.copy()
    df["Children"] = df["Children"].fillna(0)
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]

    # Fixed-rule row removal (no statistics learned from the data).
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

    # Outcome for post-hoc display only; same index as the returned frame.
    posthoc = df[["IsCanceled"]].copy()

    # Keep ONLY the selected columns (drops outcome, post-booking fields,
    # identifiers and the raw columns used to build TotalNights/TotalGuests).
    df = df[CLUSTER_NUMERIC + CLUSTER_CATEGORICAL].copy()
    assert not set(ENGINEERING_SOURCES) & set(df.columns)

    info = {
        "rows_before": rows_before,
        "rows_after": len(df),
        "duplicates_found": duplicates_found,
        "thresholds": thresholds,
        "posthoc": posthoc,
        # extra transparency (not part of the required contract)
        "duplicates_in_selected_features": int(df.duplicated().sum()),
        "removed_adr_nonpositive": removed_adr,
        "removed_zero_guests": removed_guests,
        "clip_quantile": CLIP_QUANTILE,
    }
    return df, info


def build_clustering_preprocessor() -> ColumnTransformer:
    """Return an UNFITTED ColumnTransformer for the clustering features."""
    log_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])
    plain_numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore", min_frequency=0.01, sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("log_num", log_numeric, LOG_COLUMNS),
            ("num", plain_numeric, PLAIN_NUMERIC),
            ("cat", categorical, CLUSTER_CATEGORICAL),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def save_preprocessor(preprocessor, path) -> None:
    """Save a (fitted) preprocessor with joblib. artifacts/ is gitignored."""
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, path)
