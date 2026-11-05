"""B3 - Regression preprocessing pipeline for ADR (City Hotel, H2.csv).

Design rules
------------
* Input: the CLEANED dataframe from clean.py (and, for inference, a one-row
  dataframe with the same raw booking fields from the form).
* Everything that LEARNS from data (imputation values, rare-level grouping,
  one-hot categories, scaling) lives inside the sklearn Pipeline, so it is
  fitted on the training fold only (also inside every CV fold).
* Everything that is a fixed rule (derived features such as TotalNights) lives
  in FeatureAdder, which learns nothing.
* The log1p(ADR) target transform is applied by TransformedTargetRegressor, so
  models are trained on log scale but predict / are scored in ADR units.

Typical use
-----------
    from src.preprocessing.regression_pipeline import split_xy, build_regression_pipeline
    X_train, y_train = split_xy(reg_train)
    pipe = build_regression_pipeline(Ridge(alpha=1.0), scale=True)       # linear model
    pipe = build_regression_pipeline(RandomForestRegressor(), scale=False)  # trees
    pipe.fit(X_train, y_train); pipe.predict(X_new)                      # ADR units
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "ADR"

# Columns removed because they are not known at the prediction point (see B2 table)
# or are the target itself. ZeroNights is an artefact of clean.py: FeatureAdder
# recomputes it from the raw night counts so inference does not need it.
DROP_COLS = ["IsCanceled", "AssignedRoomType", "ReservationStatus",
             "ReservationStatusDate", "ZeroNights", TARGET]

# Raw columns the model uses (B2 "Keep" list)
RAW_NUMERIC = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "BookingChanges", "DaysInWaitingList", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]
RAW_CATEGORICAL = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "DepositType", "Agent", "Company", "CustomerType",
]
RAW_INPUT_COLUMNS = RAW_NUMERIC + RAW_CATEGORICAL   # exactly what the form must supply

# Derived (fixed-rule) features
DERIVED_NUMERIC = ["TotalNights", "TotalGuests", "ZeroNights", "HasCompany"]
NUMERIC = RAW_NUMERIC + DERIVED_NUMERIC
CATEGORICAL = RAW_CATEGORICAL

# Levels seen in fewer than this share of TRAIN rows are grouped into one
# "infrequent" bucket (Country ~166 levels, Agent ~224, Company ~200+ otherwise).
MIN_FREQUENCY = 0.005


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Deterministic feature engineering. Learns nothing (safe before/inside CV)."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        missing = [c for c in RAW_INPUT_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        X = X[RAW_INPUT_COLUMNS]                      # drop everything else (e.g. leaky cols)
        for c in CATEGORICAL:                         # category dtype / NaN -> clean strings
            X[c] = X[c].astype("object").where(X[c].notna(), "Unknown").astype(str).str.strip()
        X["Children"] = X["Children"].fillna(0)
        X["TotalNights"] = X["StaysInWeekendNights"] + X["StaysInWeekNights"]
        X["TotalGuests"] = X["Adults"] + X["Children"] + X["Babies"]
        X["ZeroNights"] = (X["TotalNights"] == 0).astype(int)
        X["HasCompany"] = (X["Company"] != "Unknown").astype(int)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(RAW_INPUT_COLUMNS + DERIVED_NUMERIC, dtype=object)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features (leaky/target columns removed) and target."""
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    return X, df[TARGET]


def build_preprocessor(scale: bool = True) -> Pipeline:
    """FeatureAdder -> ColumnTransformer. Set scale=True for linear/SVR/KNN/MLP,
    scale=False for trees (RF, XGBoost), where scaling changes nothing."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=MIN_FREQUENCY, sparse_output=True)),
    ]
    ct = ColumnTransformer(
        [("num", Pipeline(num_steps), NUMERIC),
         ("cat", Pipeline(cat_steps), CATEGORICAL)],
        sparse_threshold=0.3, verbose_feature_names_out=False)
    return Pipeline([("features", FeatureAdder()), ("encode", ct)])


def build_regression_pipeline(estimator, scale: bool = True, log_target: bool = True) -> Pipeline:
    """Full pipeline: preprocessing + model (+ log1p target). Predicts ADR in original units."""
    model = clone(estimator)
    if log_target:
        model = TransformedTargetRegressor(regressor=model, func=np.log1p,
                                           inverse_func=np.expm1, check_inverse=False)
    return Pipeline([("prep", build_preprocessor(scale)), ("model", model)])


# --------------------------------------------------------------------------- #
# Smoke test:  python -m src.preprocessing.regression_pipeline --input data/H2.csv
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from src.preprocessing.clean import clean_data, regression_rows

    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/H2.csv")
    args = ap.parse_args()

    clean, _ = clean_data(pd.read_csv(args.input))
    train, test = train_test_split(clean, test_size=0.2, random_state=42)   # stub for A1
    train, _ = regression_rows(train)
    test, _ = regression_rows(test)
    X_train, y_train = split_xy(train)
    X_test, y_test = split_xy(test)
    print("Train/test:", X_train.shape, X_test.shape)

    for name, est, sc in [("Ridge", Ridge(alpha=1.0), True),
                          ("RandomForest(small)", RandomForestRegressor(
                              n_estimators=100, n_jobs=-1, random_state=42), False)]:
        pipe = build_regression_pipeline(est, scale=sc).fit(X_train, y_train)
        p = pipe.predict(X_test)
        print(f"{name:20s} MAE={mean_absolute_error(y_test, p):.2f} "
              f"RMSE={mean_squared_error(y_test, p) ** 0.5:.2f} R2={r2_score(y_test, p):.3f}")
    print("Encoded feature count:", pipe.named_steps["prep"].named_steps["encode"]
          .get_feature_names_out().shape[0])