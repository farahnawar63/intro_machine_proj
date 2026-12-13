
"""Ridge Regression baseline: default settings, 5-fold CV on TRAIN data only.

Run from the repo root:
    python -m src.regression.ridge_model
"""

import time
import pandas as pd
from sklearn.linear_model import Ridge
from src.preprocessing.regression_pipeline import build_regression_pipeline
from src.regression.regression_models import ( SEED, RESULTS_PATH, prepare_data,evaluate_cv_model)

def build_ridge_baseline():
    """Build the untuned Ridge pipeline."""
    model = Ridge(alpha=1.0)

    return build_regression_pipeline(
        model,
        scale=True
    )


def run_ridge_baseline():
    """Evaluate Ridge baseline using 5-fold CV on training data only."""

    # Prepare data
    X_train, _X_test, y_train, _y_test, cv = prepare_data()

    # Build model
    model = build_ridge_baseline()

    # Evaluate baseline
    start = time.time()

    row = evaluate_cv_model( "Ridge", model,  X_train, y_train, cv )

    elapsed = time.time() - start

    row["Stage"] = "Baseline"

    # Save results
    df = pd.DataFrame([row])[
        ["Model", "MAE", "MSE", "RMSE", "R2", "Stage"]
    ]

    df.to_csv( RESULTS_PATH, mode="a", header=not RESULTS_PATH.exists(), index=False)

    print(f"Ridge baseline completed in {elapsed:.1f} seconds")
    print(df.to_string(index=False))

    return df

if __name__ == "__main__":
    run_ridge_baseline()
    
