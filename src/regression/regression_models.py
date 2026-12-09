
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (train_test_split, KFold,cross_validate,GridSearchCV, RandomizedSearchCV)
from sklearn.metrics import ( mean_absolute_error, mean_squared_error,r2_score)
#prevent data leakage 
from src.preprocessing.clean import clean_data, regression_rows
from src.preprocessing.regression_pipeline import ( build_regression_pipeline,split_xy)

# Configuration
SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "H2.csv"
RESULTS_PATH = Path(__file__).resolve().parents[2] / "outputs" / "regression" / "results_regression.csv"
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

def prepare_data():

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

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED
    )

    # 5-fold cross-validation
    cv = KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    return X_train, X_test, y_train, y_test, cv
def create_baseline_models():

    ridge_model = build_regression_pipeline(
        Ridge(alpha=1.0),
        scale=True
    )

    rf_model = build_regression_pipeline(
        RandomForestRegressor(
            random_state=SEED,
            n_jobs=-1
        ),
        scale=False
    )

    baseline_models = {
        "Ridge": ridge_model,
        "Random Forest": rf_model
    }

    return baseline_models  
def evaluate_cv_model(name, model, X_train, y_train, cv):

    scoring = {
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }

    results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    return {
        "Model": name,
        "MAE": -results["test_MAE"].mean(),
        "MSE": -results["test_MSE"].mean(),
        "RMSE": -results["test_RMSE"].mean(),
        "R2": results["test_R2"].mean()
    }
def run_baseline_evaluation():

    # Prepare the data
    X_train, X_test, y_train, y_test, cv = prepare_data()

    # Create baseline models
    models = create_baseline_models()

    # Evaluate each model
    baseline_results = []

    for name, model in models.items():

        print(f"Evaluating {name}...")

        result = evaluate_cv_model(
            name,
            model,
            X_train,
            y_train,
            cv
        )

        baseline_results.append(result)

    # Create results table
    results_df = pd.DataFrame(baseline_results)

    print("\nBaseline Results:")
    print(results_df)

    return results_df

def run_hyperparameter_tuning():

    X_train, X_test, y_train, y_test, cv = prepare_data()

    scoring = {
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }

    # 1. Ridge Regression - GridSearchCV

    ridge_model = build_regression_pipeline(
        Ridge(),
        scale=True
    )

    ridge_param_grid = {
        "model__regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]
    }

    ridge_grid_search = GridSearchCV(
        estimator=ridge_model,
        param_grid=ridge_param_grid,
        scoring=scoring,
        refit="RMSE",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        return_train_score=True
    )

    start = time.time()
    ridge_grid_search.fit(X_train, y_train)
    ridge_tuning_time = time.time() - start

    print("\nRidge Best Parameters:")
    print(ridge_grid_search.best_params_)
    print("Ridge Best CV RMSE:", -ridge_grid_search.best_score_)

    # 2. Random Forest - RandomizedSearchCV

    rf_model = build_regression_pipeline(
        RandomForestRegressor(random_state=SEED, n_jobs=1),
        scale=False
    )

    rf_param_distributions = {
        "model__regressor__n_estimators": [100, 200, 300, 400],
        "model__regressor__max_depth": [None, 10, 20, 30, 40],
        "model__regressor__min_samples_split": [2, 5, 10],
        "model__regressor__min_samples_leaf": [1, 2, 4],
        "model__regressor__max_features": ["sqrt", 0.5, 1.0]
    }

    rf_random_search = RandomizedSearchCV(
        estimator=rf_model,
        param_distributions=rf_param_distributions,
        n_iter=30,
        scoring=scoring,
        refit="RMSE",
        cv=cv,
        n_jobs=-1,
        verbose=2,
        random_state=SEED,
        return_train_score=True
    )

    start = time.time()
    rf_random_search.fit(X_train, y_train)
    rf_tuning_time = time.time() - start

    print("\nRandom Forest Best Parameters:")
    print(rf_random_search.best_params_)
    print("Random Forest Best CV RMSE:", -rf_random_search.best_score_)

    return ridge_grid_search, rf_random_search