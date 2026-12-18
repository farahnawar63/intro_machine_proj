"""LDA for the classification task: Logistic Regression, Random Forest and XGBoost.

Each model is the same tuned model as in results_classification.csv, but with
preprocessing -> LDA (1 component) -> model. The result is one `lda_1` row per
model in outputs/classification/pca_comparison.csv, next to its `original` and
`pca_19` rows.

The best hyperparameters are read from outputs/results_classification.csv
(the tuned row of each model), so no extra tuning file is needed.

Run from the project root:
    python src/classification/lda.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.classification.experiment import RESULTS_CSV, cv_scores
from src.classification.logistic_regression import build_model as build_logistic_regression
from src.classification.pca import KIND, OUT_DIR, PCA_CSV, VERSION, log_pca_result
from src.classification.random_forest import build_model as build_random_forest
from src.classification.xgb_classifier import build_model as build_xgboost
from src.preprocessing.classification_preprocessing import (build_preprocessor,
                                                            prepare_classification_data)

PCA_COMPONENTS = 19
LDA_COMPONENTS = 1

# name in pca_comparison.csv -> (name of its tuned row in results_classification.csv, build_model)
MODELS = {
    "logistic_regression": ("logistic_regression_df2", build_logistic_regression),
    "random_forest": ("random_forest", build_random_forest),
    "xgboost": ("xgboost", build_xgboost),
}


def tuned_params(results_name, path=RESULTS_CSV) -> dict:
    """Best hyperparameters of a model = its 'tuned' row in results_classification.csv."""
    table = pd.read_csv(path)
    row = table[(table["model"] == results_name) & (table["stage"] == "tuned")]
    if row.empty:
        raise ValueError(f"No tuned row for '{results_name}' in {path}. Tune the model first.")
    return json.loads(row.iloc[-1]["params"])


def plot_lda_projection(X, y, path=OUT_DIR / "lda_projection.png"):
    Z = build_preprocessor(VERSION, KIND).fit_transform(X)
    projected = LinearDiscriminantAnalysis(n_components=LDA_COMPONENTS).fit_transform(Z, y)[:, 0]

    plt.figure(figsize=(7, 4))
    for label, title in [(0, "Not canceled"), (1, "Canceled")]:
        plt.hist(projected[y.to_numpy() == label], bins=60, alpha=0.6, label=title)
    plt.xlabel("LDA component 1")
    plt.ylabel("Bookings")
    plt.title("LDA projection of the training data")
    plt.legend()
    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.show()


def with_lda(build_model, params=None):
    """Same classifier as build_model(params), but preprocessing -> LDA -> model.

    LDA is a pipeline step, so inside cross-validation it is re-fitted on the
    training folds only (no leakage from the validation fold).
    """
    model = build_model(params).named_steps["model"]
    return Pipeline([
        ("prep", build_preprocessor(VERSION, KIND)),
        ("lda", LinearDiscriminantAnalysis(n_components=LDA_COMPONENTS)),
        ("model", model),
    ])


def compare_lda(name, X, y):
    """5-fold CV of the tuned model with LDA; adds its lda_1 row to pca_comparison.csv."""
    results_name, build_model = MODELS[name]
    row = {"model": name, "features": f"lda_{LDA_COMPONENTS}", "n_features": LDA_COMPONENTS}
    row.update(cv_scores(with_lda(build_model, tuned_params(results_name)), X, y))
    return log_pca_result(row)


def plot_lda_comparison(path=OUT_DIR / "lda_comparison.png"):
    """CV F1 of original vs PCA vs LDA for every model."""
    columns = ["original", f"pca_{PCA_COMPONENTS}", f"lda_{LDA_COMPONENTS}"]
    table = pd.read_csv(PCA_CSV)
    table = table[table["model"].isin(MODELS)].pivot(index="model", columns="features", values="cv_f1")
    table = table.loc[[m for m in MODELS if m in table.index],
                      [c for c in columns if c in table.columns]]

    ax = table.plot.bar(figsize=(7, 4), rot=0)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8)
    ax.set_xlabel("")
    ax.set_ylabel("CV F1")
    ax.set_ylim(0, max(0.8, table.max().max() + 0.05))
    ax.set_title("Original vs PCA vs LDA")
    ax.legend(title="features", loc="upper right", ncol=3, fontsize=8)
    plt.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.show()
    return table


def main():
    X_train, _, y_train, _ = prepare_classification_data()
    for name in MODELS:
        table = compare_lda(name, X_train, y_train)
        print(table[table["model"] == name].to_string(index=False))
    plot_lda_projection(X_train, y_train)
    print(plot_lda_comparison())


if __name__ == "__main__":
    main()
