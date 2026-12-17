"""Rebuild the final XGBoost model from the saved best parameters.

The .joblib file is not in GitHub, so run this once after cloning.
It does not search again and does not touch the results CSV.

Run from the repo root:
    python -m src.regression.train_final
"""
import json
from pathlib import Path

import joblib
from xgboost import XGBRegressor

from src.preprocessing.regression_pipeline import build_regression_pipeline
from src.regression.regression_models import SEED, prepare_data

ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "outputs" / "regression" / "xgboost_tuning.json"
MODEL_PATH = ROOT / "artifacts" / "xgboost_tuned.joblib"


def train_final():
    # Best parameters found earlier by Optuna
    params = json.loads(PARAMS_PATH.read_text())["best_params"]

    # Same split as before, we only fit on the training part
    X_train, _X_test, y_train, _y_test, _cv = prepare_data()

    model = XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist", **params)
    pipe = build_regression_pipeline(model, scale=False)
    pipe.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_final()
