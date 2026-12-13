
"""Ridge Regression tuning using GridSearchCV.

Run from the project root:
python -m src.regression.ridge_tuning
"""

from pathlib import Path
import pandas as pd
from sklearn.linear_model import Ridge

from src.regression.regression_models import prepare_data
from src.tuning.search import tune_grid


ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = ROOT / "outputs" / "regression" / "results_regression.csv"

SPACE = {
    "alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
}


def run_ridge_tuning():

    # Prepare training data
    X_train, _X_test, y_train, _y_test, _cv = prepare_data()

    # Run GridSearchCV using search.py
    row, best = tune_grid(
        "Ridge",
        Ridge(),
        SPACE,
        X_train,
        y_train,
        scale=True
    )

    # Convert tuning results to the same CSV format as baseline
    result = pd.DataFrame([{
        "Model": "Ridge",
        "MAE": row["cv_mae"],
        "MSE": row["cv_rmse"] ** 2,
        "RMSE": row["cv_rmse"],
        "R2": row["cv_r2"],
        "Stage": "Tuned"
    }])

    # Save results
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(
        RESULTS_PATH,
        mode="a",
        header=not RESULTS_PATH.exists(),
        index=False
    )

    print("\nRidge Tuning Completed!")
    print("Best Parameters:", row["best_params"])
    print("Best CV RMSE:", row["cv_rmse"])
    print("Best CV MAE:", row["cv_mae"])
    print("Best CV R2:", row["cv_r2"])
    print(result.to_string(index=False))

    return best


if __name__ == "__main__":
    run_ridge_tuning()
