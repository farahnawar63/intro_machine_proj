
"""Random Forest baseline: default settings, 5-fold CV on TRAIN data only.

Run from the repo root:
    python -m src.regression.random_forest_model
"""

import time
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from src.preprocessing.regression_pipeline import build_regression_pipeline
from src.regression.regression_models import (SEED, RESULTS_PATH,  prepare_data, evaluate_cv_model)

def build_random_forest_baseline():
    """Build the untuned Random Forest pipeline."""

    model = RandomForestRegressor( random_state=SEED, n_jobs=-1 )

    return build_regression_pipeline( model, scale=False )


def run_random_forest_baseline():
    """Evaluate Random Forest baseline using 5-fold CV."""

    # Prepare data
    X_train, _X_test, y_train, _y_test, cv = prepare_data()

    # Build model
    model = build_random_forest_baseline()

    # Evaluate baseline
    start = time.time()

    row = evaluate_cv_model(  "Random Forest",  model, X_train, y_train,cv )

    elapsed = time.time() - start

    row["Stage"] = "Baseline"

    # Save results
    df = pd.DataFrame([row])[
        ["Model", "MAE", "MSE", "RMSE", "R2", "Stage"]
    ]

    df.to_csv(
        RESULTS_PATH,
        mode="a",
        header=not RESULTS_PATH.exists(),
        index=False
    )

    print(f"Random Forest baseline completed in {elapsed:.1f} seconds")
    print(df.to_string(index=False))

    return df

if __name__ == "__main__":
    run_random_forest_baseline()
