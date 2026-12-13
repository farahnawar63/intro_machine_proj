
"""Random Forest hyperparameter tuning using RandomizedSearchCV.

Uses 5-fold CV on training data only.

Run from the repo root:
    python -m src.regression.random_forest_tuning
"""

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from src.regression.regression_models import SEED, prepare_data
from src.tuning.search import tune


# Save results in the same CSV as our baseline models
ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "outputs" / "regression" / "results_regression.csv"


# Random Forest search space
SPACE = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [None, 10, 20, 30, 40],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.5, 1.0]
}


def run_random_forest_tuning():

    # 1. Prepare training data
    X_train, _X_test, y_train, _y_test, _cv = prepare_data()

    # 2. Create Random Forest estimator
    model = RandomForestRegressor(
        random_state=SEED,
        n_jobs=1
    )

    # 3. Run RandomizedSearchCV using shared search.py
    row, best = tune(  "Random Forest", model, SPACE,X_train, y_train, n_iter=30,  scale=False )

    # 4. Save results using the same CSV format as baseline
    import pandas as pd

    result = pd.DataFrame([{
        "Model": "Random Forest",
        "MAE": row["cv_mae"],
        "MSE": row["cv_rmse"] ** 2,
        "RMSE": row["cv_rmse"],
        "R2": row["cv_r2"],
        "Stage": "Tuned"
    }])

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        RESULTS_PATH,
        mode="a",
        header=not RESULTS_PATH.exists(),
        index=False
    )

    # 5. Display results
    print("\nRandom Forest Tuning Completed!")
    print("Best Parameters:", row["best_params"])
    print("Best CV RMSE:", row["cv_rmse"])
    print("Best CV MAE:", row["cv_mae"])
    print("Best CV R2:", row["cv_r2"])
    print(result.to_string(index=False))

    return best

if __name__ == "__main__":
    run_random_forest_tuning()
