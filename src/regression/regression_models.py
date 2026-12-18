
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_validate

from src.preprocessing.clean import clean_data, regression_rows
from src.preprocessing.regression_pipeline import split_xy

# Configuration
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "H2.csv"

RESULTS_PATH = (
    Path(__file__).resolve().parents[2]
    / "outputs"
    / "regression"
    / "results_regression.csv"
)

RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

# Evaluation metrics
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}

def prepare_data():
    """Load, clean, and split the dataset."""

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # Clean dataset
    cleaned_df, cleaning_log = clean_data(df)

    # Keep valid rows for regression
    reg_df, cleaning_log = regression_rows(cleaned_df, cleaning_log)

    # Separate features and target
    X, y = split_xy(reg_df)

    # Remove rows with missing target
    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED
    )

    # 5-fold cross-validation on training data
    cv = KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    return X_train, X_test, y_train, y_test, cv

def evaluate_cv_model(name, model, X_train, y_train, cv):
    """Evaluate a model using cross-validation."""

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        n_jobs=-1
    )

    return {
        "Model": name,
        "MAE": -results["test_MAE"].mean(),
        "MSE": -results["test_MSE"].mean(),
        "RMSE": -results["test_RMSE"].mean(),
        "R2": results["test_R2"].mean()
    }

    # The preprocessing must be inside the pipeline,
    # so that each fold learns its preprocessing parameters from its training portion only.
    #to avoid data leakage.