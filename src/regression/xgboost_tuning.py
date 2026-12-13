"""XGBoost tuning with Optuna (TPE / Bayesian search).

Same 5-fold CV and RMSE as the other models, so results are comparable.
Run from the repo root:
    python -m src.regression.xgboost_tuning
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBRegressor

from src.regression.regression_models import SEED, RESULTS_PATH, prepare_data
from src.tuning.search import tune_optuna

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "regression"
ARTIFACT_DIR = ROOT / "artifacts"

# Readable copy of the search space, saved for the report
SPACE = {"learning_rate": "loguniform(0.01, 0.3)", "max_depth": "int(3, 10)",
         "subsample": "uniform(0.6, 1.0)", "n_estimators": "int(200, 1000, step=100)"}


def space(trial):
    """Values Optuna picks for one trial."""
    return {
        # Size of each tree's correction step. 
        # Log scale: 0.01->0.02 matters as much as 0.1->0.2
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        # Deeper trees learn more complex patterns but overfit more easily
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        # Each tree sees a random share of rows -> less overfitting
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        # Number of trees (small learning_rate needs more trees)
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000, step=100),
    }


if __name__ == "__main__":
    # 1. Same split as the other models; the test set stays untouched
    X_train, _X_test, y_train, _y_test, _cv = prepare_data()

    # 2. Run the Optuna search (trees -> no scaling)
    base = XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist")
    row, best, study = tune_optuna("XGBoost", base, space, X_train, y_train,
                                   scale=False, space_desc=SPACE)

    # 3. Add the tuned row in the same format as the other models
    #    (MSE here = mean CV RMSE squared, an approximation)
    out = pd.DataFrame([{"Model": "XGBoost", "MAE": row["cv_mae"], "MSE": row["cv_rmse"] ** 2,
                         "RMSE": row["cv_rmse"], "R2": row["cv_r2"], "Stage": "Tuned"}])
    out.to_csv(RESULTS_PATH, mode="a", header=not RESULTS_PATH.exists(), index=False)

    # 4. Save search space, metric and best params (the spec asks for all three)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "xgboost_tuning.json", "w") as f:
        json.dump({"method": "Optuna TPE, 40 trials, 5-fold CV, metric RMSE",
                   "space": SPACE, "best_params": study.best_params}, f, indent=2)
    study.trials_dataframe().to_csv(OUT_DIR / "xgboost_optuna_trials.csv", index=False)

    # 5. Save the fitted pipeline for prediction later (.joblib is gitignored)
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(best, ARTIFACT_DIR / "xgboost_tuned.joblib")
    print(out.to_string(index=False))