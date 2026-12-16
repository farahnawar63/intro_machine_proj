"""Add best parameters and training time to the regression results table.

Fits each model once on the training set and times it.
It does not use the test set and does not change any scores.

Run from the repo root:
    python -m src.regression.training_times
"""
import json
import time

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from src.preprocessing.regression_pipeline import build_regression_pipeline
from src.regression.regression_models import RESULTS_PATH, SEED, prepare_data

# model name: (model with default settings, scale the numbers?, tuning file)
MODELS = {
    "Ridge": (Ridge(), True, "ridge_tuning.json"),
    "Random Forest": (RandomForestRegressor(random_state=SEED, n_jobs=-1),
                      False, "random_forest_tuning.json"),
    "XGBoost": (XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist"),
                False, "xgboost_tuning.json"),
}


def time_fit(model, scale, X, y):
    """Fit the full pipeline once and return the seconds it took."""
    pipe = build_regression_pipeline(model, scale=scale)
    start = time.perf_counter()
    pipe.fit(X, y)
    return round(time.perf_counter() - start, 2)


def main():
    X_train, _X_test, y_train, _y_test, _cv = prepare_data()
    results = pd.read_csv(RESULTS_PATH)
    results["BestParams"] = results.get("BestParams", pd.Series(dtype=object)).astype(object)

    for name, (model, scale, file) in MODELS.items():
        params = json.loads((RESULTS_PATH.parent / file).read_text())["best_params"]
        is_model = results["Model"] == name

        # Default settings
        seconds = time_fit(model, scale, X_train, y_train)
        rows = is_model & (results["Stage"] == "Baseline")
        results.loc[rows, "BestParams"] = "default"
        results.loc[rows, "TrainTimeSec"] = seconds

        # Tuned settings (the Test row is the same fitted model)
        model.set_params(**params)
        seconds = time_fit(model, scale, X_train, y_train)
        rows = is_model & results["Stage"].isin(["Tuned", "Test"])
        results.loc[rows, "BestParams"] = json.dumps(params)
        results.loc[rows, "TrainTimeSec"] = seconds

    results.to_csv(RESULTS_PATH, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
