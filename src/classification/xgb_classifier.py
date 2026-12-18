"""XGBoost classifier for IsCanceled (Part: Habiba)

build_model() > Pipeline (preprocessing + XGBClassifier)
search_space() > hyperparameters Optuna tries during tuning
"""
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessing.classification_preprocessing import build_preprocessor

NAME = "xgboost"
VERSION = "df2"   # clean feature set (leakage columns removed);
KIND = "tree"     # trees: ordinal encoding, no scaling
SEED = 42

# not canceled / canceled in the training data (~70/30) = 2.33
POS_WEIGHT = round(0.70 / 0.30, 2)


def build_model(params=None, version=VERSION):
    """Preprocessing + XGBoost in one Pipeline
    params=None > baseline , params=dict > tuned 
    """
    params = params or {}
    model = XGBClassifier(random_state=SEED, n_jobs=-1, **params)
    return Pipeline([
        ("prep", build_preprocessor(version, KIND)),
        ("model", model),
    ])

def search_space(trial):
    """Search space for Optuna (one value per hyperparameter per trial)."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "scale_pos_weight": trial.suggest_categorical("scale_pos_weight", [1.0, POS_WEIGHT]),
    }


# Readable copy of the search space 
SEARCH_SPACE_DESC = {
    "n_estimators": "int 100-600, step 50",
    "max_depth": "int 3-10",
    "learning_rate": "float 0.01-0.3 (log scale)",
    "subsample": "float 0.6-1.0",
    "colsample_bytree": "float 0.6-1.0",
    "min_child_weight": "int 1-10",
    "scale_pos_weight": [1.0, POS_WEIGHT],
}
