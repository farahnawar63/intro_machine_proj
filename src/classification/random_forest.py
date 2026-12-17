"""Random Forest classifier for IsCanceled (owner: Habiba).

build_model(params=None) -> Pipeline (Farah's preprocessing + RandomForestClassifier)
search_space(trial)      -> hyperparameters Optuna tries during tuning
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

# TEMPORARY: switch to src.preprocessing.classification_preprocessing when Farah pushes it
from src.classification.temp_preprocessing import build_preprocessor

NAME = "random_forest"
VERSION = "df2"   # clean feature set (leakage columns removed)
KIND = "tree"     # trees: label encoding, no scaling
SEED = 42


def build_model(params=None):
    """Preprocessing + Random Forest in one Pipeline.

    params=None -> baseline: scikit-learn defaults (only the seed and n_jobs are set).
    params=dict -> tuned: the best values found by Optuna.
    """
    params = params or {}
    model = RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    return Pipeline([
        ("prep", build_preprocessor(VERSION, KIND)),
        ("model", model),
    ])


def search_space(trial):
    """Search space for Optuna (one value per hyperparameter per trial)."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 5, 30),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


# Readable copy of the search space for the results CSV and the report
SEARCH_SPACE_DESC = {
    "n_estimators": "int 100-500, step 50",
    "max_depth": "int 5-30",
    "min_samples_leaf": "int 1-20",
    "max_features": ["sqrt", "log2", 0.5],
    "class_weight": [None, "balanced"],
}