
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.regression.regression_models import (
    prepare_data,
    RESULTS_PATH
)


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "xgboost_tuned.joblib"


def main():
    # Load the saved, fitted XGBoost pipeline
    model = joblib.load(MODEL_PATH)

    # Get the same train/test split (seed 42)
    X_train, X_test, y_train, y_test, cv = prepare_data()

    # Evaluate once on the untouched test set
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\nFINAL TEST RESULTS - XGBoost")
    print(f"MAE:  {mae:.4f}")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    # Read existing results
    results = pd.read_csv(RESULTS_PATH)

    # Create the new final test row
    row = {}

    for col in results.columns:
        if col in ("Model", "model"):
            row[col] = "XGBoost"
        elif col in ("Stage", "stage"):
            row[col] = "Test"
        elif col in ("MAE", "mae", "test_mae"):
            row[col] = mae
        elif col in ("MSE", "mse", "test_mse"):
            row[col] = mse
        elif col in ("RMSE", "rmse", "test_rmse"):
            row[col] = rmse
        elif col in ("R2", "r2", "test_r2"):
            row[col] = r2
        else:
            row[col] = None

    # Remove old XGBoost final test rows
    if "Stage" in results.columns:
        results = results[
            ~(
                (results["Model"] == "XGBoost") &
                (results["Stage"].isin(["Test", "Final Test"]))
            )
        ]

    # Add the latest final test result
    results = pd.concat(
        [results, pd.DataFrame([row])],
        ignore_index=True
    )

    # Save results
    results.to_csv(RESULTS_PATH, index=False)

    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
