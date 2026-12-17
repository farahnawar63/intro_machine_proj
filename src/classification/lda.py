import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2])) 

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.classification.experiment import cv_scores
from src.classification.logistic_regression import build_model
from src.classification.pca import (KIND, OUT_DIR, PCA_CSV, VERSION, compare_pca,
                                    load_best_params, log_pca_result)
from src.preprocessing.classification_preprocessing import (build_preprocessor,
                                                            prepare_classification_data)

NAME = "logistic_regression"
PCA_COMPONENTS = 19
LDA_COMPONENTS = 1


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
    model = build_model(params).named_steps["model"]
    return Pipeline([
        ("prep", build_preprocessor(VERSION, KIND)),
        ("lda", LinearDiscriminantAnalysis(n_components=LDA_COMPONENTS)),
        ("model", model),
    ])


def compare_lda(name, build_model, X, y):
    compare_pca(name, build_model, X, y, PCA_COMPONENTS)

    row = {"model": name, "features": f"lda_{LDA_COMPONENTS}", "n_features": LDA_COMPONENTS}
    row.update(cv_scores(with_lda(build_model, load_best_params(name)), X, y))
    return log_pca_result(row)


def plot_lda_comparison(name, path=OUT_DIR / "lda_comparison.png"):
    table = pd.read_csv(PCA_CSV)
    table = table[table["model"] == name].set_index("features")

    ax = table["cv_f1"].plot.bar(figsize=(6, 4), rot=0)
    ax.bar_label(ax.containers[0], fmt="%.3f")
    ax.set_xlabel("")
    ax.set_ylabel("CV F1")
    ax.set_title("Original vs PCA vs LDA")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()


def main():
    X_train, _, y_train, _ = prepare_classification_data()
    table = compare_lda(NAME, build_model, X_train, y_train)
    print(table[table["model"] == NAME].to_string(index=False))
    plot_lda_projection(X_train, y_train)
    plot_lda_comparison(NAME)


if __name__ == "__main__":
    main()
