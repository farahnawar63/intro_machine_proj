"""Unit tests for Task C feature selection and preprocessing (synthetic CSV only)."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features.clustering_features import (  # noqa: E402
    CLUSTER_CATEGORICAL,
    CLUSTER_NUMERIC,
    ENGINEERING_SOURCES,
    EXCLUDED,
    get_cluster_features,
)
from src.preprocessing.clustering_preprocessing import (  # noqa: E402
    BINARY_NUMERIC,
    build_clustering_preprocessor,
    load_clustering_frame,
    save_preprocessor,
)


def _make_synthetic_h2_csv(path: Path) -> Path:
    """Create a small H2-like CSV covering padding, NULLs, invalid rows, and outliers."""
    rng = np.random.default_rng(42)
    n_valid = 60
    rows = {
        "IsCanceled": rng.integers(0, 2, size=n_valid),
        "LeadTime": rng.integers(0, 180, size=n_valid).astype(float),
        "StaysInWeekendNights": rng.integers(0, 3, size=n_valid),
        "StaysInWeekNights": rng.integers(1, 5, size=n_valid),
        "Adults": rng.integers(1, 4, size=n_valid),
        "Children": rng.choice([0.0, 0.0, 1.0], size=n_valid),
        "Babies": np.zeros(n_valid, dtype=int),
        "ADR": rng.uniform(60.0, 200.0, size=n_valid),
        "PreviousCancellations": rng.choice([0, 0, 0, 1, 15], size=n_valid),
        "IsRepeatedGuest": rng.choice([0, 0, 0, 0, 1], size=n_valid),
        "MarketSegment": rng.choice(["Online TA  ", "Groups   ", "Offline TA/TO"], size=n_valid),
        "DepositType": rng.choice(["No Deposit ", "Non Refund"], size=n_valid),
        "CustomerType": rng.choice(["Transient", "Transient-Party  "], size=n_valid),
        # Extra columns that must be excluded
        "Meal": rng.choice(["BB       ", "HB  "], size=n_valid),
        "Country": rng.choice(["PRT", "GBR", "NULL   "], size=n_valid),
    }
    df = pd.DataFrame(rows)
    # Inject a missing Children value (should become 0)
    df.loc[0, "Children"] = np.nan
    # Inject extreme right-tail outliers (should be clipped at 99th percentile)
    df.loc[1, "ADR"] = 5400.0
    df.loc[2, "LeadTime"] = 999.0
    # Inject invalid rows that must be removed
    bad_rows = pd.DataFrame([
        {**df.iloc[3].to_dict(), "ADR": 0.0},                                  # ADR <= 0
        {**df.iloc[4].to_dict(), "ADR": -10.0},                                # ADR < 0
        {**df.iloc[5].to_dict(), "Adults": 0, "Children": 0.0, "Babies": 0},   # TotalGuests == 0
    ])
    full = pd.concat([df, bad_rows], ignore_index=True)
    full.to_csv(path, index=False)
    return path


def test_feature_contract_and_no_leakage():
    feats = get_cluster_features()
    assert feats["numeric"] == CLUSTER_NUMERIC
    assert feats["categorical"] == CLUSTER_CATEGORICAL
    assert len(CLUSTER_NUMERIC) + len(CLUSTER_CATEGORICAL) == 9

    selected = set(CLUSTER_NUMERIC) | set(CLUSTER_CATEGORICAL)
    assert not (selected & set(EXCLUDED))
    assert not (selected & set(ENGINEERING_SOURCES))
    for leaky in ("IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType"):
        assert leaky in EXCLUDED
        assert leaky not in selected


def test_load_clustering_frame_cleans_engineers_and_aligns(tmp_path):
    csv_path = _make_synthetic_h2_csv(tmp_path / "H2_synth.csv")
    df, info = load_clustering_frame(csv_path)

    # Exact schema & leakage checks
    assert list(df.columns) == CLUSTER_NUMERIC + CLUSTER_CATEGORICAL
    assert "IsCanceled" not in df.columns
    assert not (set(ENGINEERING_SOURCES) & set(df.columns))

    # Row filtering & 1-to-1 alignment
    assert info["rows_before"] == 63
    assert info["removed_adr_nonpositive"] == 2
    assert info["removed_zero_guests"] == 1
    assert info["rows_after"] == len(df) == len(info["posthoc"]) == 60
    assert list(df.index) == list(info["posthoc"].index) == list(range(len(df)))

    # Whitespace stripping
    for col in CLUSTER_CATEGORICAL:
        assert (df[col] == df[col].str.strip()).all()

    # Engineered columns & clipping
    assert set(df["HasPreviousCancellation"].unique()) <= {0, 1}
    assert (df["TotalGuests"] >= 1).all()
    assert df["ADR"].max() <= info["thresholds"]["ADR"] + 1e-9
    assert df["LeadTime"].max() <= info["thresholds"]["LeadTime"] + 1e-9
    assert df["ADR"].max() < 5400.0
    assert df["LeadTime"].max() < 999.0


def test_preprocessor_no_nans_unscaled_binary_and_reproducible(tmp_path):
    csv_path = _make_synthetic_h2_csv(tmp_path / "H2_synth.csv")
    df, _ = load_clustering_frame(csv_path)

    prep_a = build_clustering_preprocessor()
    prep_b = build_clustering_preprocessor()
    X_a = prep_a.fit_transform(df)
    X_b = prep_b.fit_transform(df)

    assert X_a.shape[0] == len(df)
    assert np.isfinite(X_a).all()
    assert np.array_equal(X_a, X_b)

    names = list(prep_a.get_feature_names_out())
    for bin_col in BINARY_NUMERIC:
        col_vals = X_a[:, names.index(bin_col)]
        assert set(np.unique(col_vals)) <= {0.0, 1.0}, f"{bin_col} should stay unscaled 0/1"


def test_save_and_reload_preprocessor_roundtrip(tmp_path):
    csv_path = _make_synthetic_h2_csv(tmp_path / "H2_synth.csv")
    df, _ = load_clustering_frame(csv_path)

    prep = build_clustering_preprocessor()
    X_before = prep.fit_transform(df)

    art_path = tmp_path / "artifacts" / "clustering_preprocessor.joblib"
    save_preprocessor(prep, art_path)
    assert art_path.exists()

    reloaded = joblib.load(art_path)
    X_after = reloaded.transform(df)
    assert np.allclose(X_before, X_after)

    # Unseen category should be ignored cleanly without raising
    unseen = df.iloc[[0]].copy()
    unseen["MarketSegment"] = "BrandNewSegment"
    X_unseen = reloaded.transform(unseen)
    assert X_unseen.shape == (1, X_before.shape[1])
    assert np.isfinite(X_unseen).all()

    # Extreme new ADR / LeadTime should be clipped by the saved PercentileClipper
    extreme = df.iloc[[0]].copy()
    extreme["ADR"] = 50000.0
    extreme["LeadTime"] = 9999.0
    capped = df.iloc[[0]].copy()
    capped["ADR"] = df["ADR"].quantile(0.99)
    capped["LeadTime"] = df["LeadTime"].quantile(0.99)
    assert np.allclose(reloaded.transform(extreme), reloaded.transform(capped))
