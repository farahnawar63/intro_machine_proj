"""Check how much the final model depends on columns that can change after booking.

Runs 5-fold CV on the training set only, with and without those columns.
The test set is not used.

Run from the repo root:
    python -m src.regression.leakage_check
"""
import json

import pandas as pd
from xgboost import XGBRegressor

from src.preprocessing.regression_pipeline import build_regression_pipeline
from src.regression.regression_models import (RESULTS_PATH, SEED, evaluate_cv_model,
                                              prepare_data)

OUT_PATH = RESULTS_PATH.parent / "leakage_check.csv"

# Columns whose values can still change after the booking is made
CHECKS = {
    "All columns (final model)": [],
    "Without BookingChanges and DaysInWaitingList": ["BookingChanges", "DaysInWaitingList"],
    "Also without parking and special requests": [
        "BookingChanges", "DaysInWaitingList",
        "RequiredCarParkingSpaces", "TotalOfSpecialRequests"],
}


def main():
    X_train, _X_test, y_train, _y_test, cv = prepare_data()
    params = json.loads((RESULTS_PATH.parent / "xgboost_tuning.json").read_text())["best_params"]

    rows = []
    for name, cols in CHECKS.items():
        # A column that is always 0 gives the model nothing to learn from,
        # so this is the same as removing it
        X = X_train.copy()
        X[cols] = 0
        model = XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist", **params)
        pipe = build_regression_pipeline(model, scale=False)
        rows.append(evaluate_cv_model(name, pipe, X, y_train, cv))

    table = pd.DataFrame(rows).rename(columns={"Model": "Features"}).round(3)
    table.to_csv(OUT_PATH, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
