from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing.classification_preprocessing import build_preprocessor

NAME = "logistic_regression"
VERSION = "df2"
KIND = "lin"
SEED = 42


def build_model(params=None, version=VERSION, weight=None):
    settings = {"max_iter": 3000, "class_weight": weight, "random_state": SEED}
    settings.update(params or {})
    return Pipeline([
        ("prep", build_preprocessor(version, KIND)),
        ("model", LogisticRegression(**settings)),
    ])


def search_space(trial):
    return {
        "C": trial.suggest_float("C", 1e-3, 100, log=True),
        "fit_intercept": trial.suggest_categorical("fit_intercept", [True, False]),
        "solver": trial.suggest_categorical("solver", ["lbfgs", "liblinear", "saga"]),
        "max_iter": trial.suggest_int("max_iter", 1000, 5000, step=1000),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "tol": trial.suggest_float("tol", 1e-5, 1e-2, log=True),
    }


SEARCH_SPACE_DESC = {
    "C": "float 0.001-100 (log scale)",
    "fit_intercept": [True, False],
    "solver": ["lbfgs", "liblinear", "saga"],
    "max_iter": "int 1000-5000, step 1000",
    "class_weight": [None, "balanced"],
    "tol": "float 1e-5 to 1e-2 (log scale)",
}
