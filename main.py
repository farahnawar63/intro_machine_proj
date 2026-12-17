"""Project command-line entry point.

    python main.py cluster --algorithm kmeans [--stage baseline|optimized|both]

Other subcommands are added by their owners as sibling subparsers in ``build_parser``.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent


def load_config(path: str | Path = "config.yaml") -> dict:
    path = Path(path)
    path = path if path.is_absolute() else REPO_ROOT / path
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


# --------------------------------------------------------------------------- #
# Clustering (owner: Omar)
# --------------------------------------------------------------------------- #
# algorithm -> stage -> "module:function". Every stage function has the signature
# fn(X, cfg, features_used=...) -> {"model", "labels" (one per row of X), "row", ...}.
# Adding an algorithm/stage = adding an entry here; modules are imported lazily.
CLUSTER_DISPATCH: dict[str, dict[str, str]] = {
    "kmeans": {
        "baseline": "src.clustering.kmeans_model:run_kmeans_baseline",
        "optimized": "src.clustering.kmeans_model:run_kmeans_optimized",
    },
    "gmm": {
        "baseline": "src.clustering.gmm_model:run_gmm_baseline",
        "optimized": "src.clustering.gmm_model:run_gmm_optimized",
    },
    "agglomerative": {
        "baseline": "src.clustering.agglomerative_model:run_agglomerative_baseline",
        "optimized": "src.clustering.agglomerative_model:run_agglomerative_optimized",
    },
    "hdbscan": {
        "baseline": "src.clustering.hdbscan_model:run_hdbscan_baseline",
        "optimized": "src.clustering.hdbscan_model:run_hdbscan_optimized",
    },
}
CLUSTER_STAGES = {"baseline": ["baseline"], "optimized": ["optimized"], "both": ["baseline", "optimized"]}
CONTRACT_MODULES = ("src.features.clustering_features", "src.preprocessing.clustering_preprocessing")


def _resolve(spec: str):
    module_name, func_name = spec.split(":")
    return getattr(importlib.import_module(module_name), func_name)


def run_cluster(args: argparse.Namespace) -> int:
    algorithms = list(CLUSTER_DISPATCH) if args.algorithm == "all" else [args.algorithm]
    stages = CLUSTER_STAGES[args.stage]
    missing = [f"{a}/{s}" for a in algorithms for s in stages if s not in CLUSTER_DISPATCH[a]]
    if missing:
        print(f"Not implemented yet: {', '.join(missing)}", file=sys.stderr)
        return 2

    cfg = load_config(args.config)
    c = cfg["clustering"]

    # Preprocessing contract (owner: Mariam) is imported lazily so the rest of the
    # CLI works before it is merged.
    try:
        from src.features.clustering_features import get_cluster_features
        from src.preprocessing.clustering_preprocessing import (
            build_clustering_preprocessor,
            load_clustering_frame,
            save_preprocessor,
        )
    except ModuleNotFoundError as exc:
        if exc.name not in CONTRACT_MODULES:
            raise
        print(f"BLOCKED: preprocessing contract not available ({exc.name}). "
              "The real-data clustering run needs Mariam's merged preprocessing.", file=sys.stderr)
        return 2

    import pandas as pd

    from src.clustering.kmeans_model import profile_clusters, save_posthoc_cancel_rate
    from src.clustering.plots import plot_pca_2d
    from src.evaluation.clustering_metrics import append_results, as_dense, resolve_path

    out_dir = resolve_path(c["output_dir"])
    art_dir = resolve_path(c["artifact_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    features = get_cluster_features()
    numeric, categorical = list(features["numeric"]), list(features["categorical"])
    features_used = numeric + categorical

    df, info = load_clustering_frame()
    print(f"Clustering frame: rows_before={info.get('rows_before')} rows_after={info.get('rows_after')} "
          f"columns={df.shape[1]} (numeric={len(numeric)}, categorical={len(categorical)})")

    preprocessor = build_clustering_preprocessor()
    X = as_dense(preprocessor.fit_transform(df))
    if X.shape[0] != len(df):
        raise RuntimeError(f"Preprocessed X has {X.shape[0]} rows but df has {len(df)}")
    save_preprocessor(preprocessor, art_dir / "clustering_preprocessor.joblib")
    print(f"Feature matrix X: {X.shape[0]} rows x {X.shape[1]} columns; "
          f"preprocessor saved to {art_dir / 'clustering_preprocessor.joblib'}")

    rows = []
    for algorithm in algorithms:
        algo_out = out_dir / algorithm
        algo_fig = out_dir / "figures" / algorithm
        for stage in stages:
            tag = f"{algorithm}_{stage}"
            print(f"Running {tag} ...")
            result = _resolve(CLUSTER_DISPATCH[algorithm][stage])(X, cfg, features_used=features_used)
            labels = result["labels"]
            rows.append(result["row"])
            profile_clusters(df, labels, tag, numeric, categorical, output_dir=algo_out)
            save_posthoc_cancel_rate(labels, info["posthoc"], tag, output_dir=algo_out)
            plot_pca_2d(X, labels, algo_fig / f"pca_{tag}.png",
                        sample=c["pca_sample"], seed=c["seed"],
                        title=f"{algorithm} {stage} clusters (k={result['row']['n_clusters']})")

    full_results = append_results(rows, out_dir / "results_clustering.csv")
    if {"baseline", "optimized"}.issubset(set(full_results["stage"].unique())):
        from src.clustering.compare import build_comparison

        comp = build_comparison(out_dir / "results_clustering.csv", output_dir=out_dir)
        print("\nBaseline vs. Optimized Comparison:")
        with pd.option_context("display.width", 200, "display.max_columns", None):
            print(comp.drop(columns=["best_params"]).to_string(index=False))

    summary = pd.DataFrame(rows).drop(columns=["features_used"])
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\nSummary (this run):")
        print(summary.to_string(index=False))
    print(f"\nOutputs written to {out_dir}")
    return 0


def run_regression_train(args: argparse.Namespace) -> int:
    """Rebuild the final regression model from the saved best parameters."""
    from src.regression.train_final import train_final

    train_final()
    return 0


# --------------------------------------------------------------------------- #
# Classification (owner: Habiba; predict_cancel: Farah)
# --------------------------------------------------------------------------- #
# model name -> module with build_model(params), search_space(trial), SEARCH_SPACE_DESC
CLASSIFICATION_MODELS = {
    "random_forest": "src.classification.random_forest",
    "xgboost": "src.classification.xgb_classifier",
}


def _classification_models(name: str) -> dict:
    names = list(CLASSIFICATION_MODELS) if name == "all" else [name]
    return {n: importlib.import_module(CLASSIFICATION_MODELS[n]) for n in names}


def _classification_data():
    from src.preprocessing.classification_preprocessing import prepare_classification_data
    return prepare_classification_data()


def run_classification_train(args: argparse.Namespace) -> int:
    """Baseline (untuned) 5-fold CV for each model; rows go to outputs/results_classification.csv."""
    from src.classification.experiment import baseline, log_result

    X_train, X_test, y_train, _ = _classification_data()
    for name, module in _classification_models(args.model).items():
        row = baseline(name, module.build_model, X_train, y_train, n_test=len(X_test))
        log_result(row)
        print(f"{name} baseline: CV F1={row['cv_f1']:.4f}  ROC-AUC={row['cv_roc_auc']:.4f}")
    return 0


def run_classification_tune(args: argparse.Namespace) -> int:
    """Optuna tuning (CV F1, train data only) for each model."""
    from src.classification.experiment import log_result, tune_optuna

    X_train, X_test, y_train, _ = _classification_data()
    for name, module in _classification_models(args.model).items():
        row, _ = tune_optuna(name, module.build_model, module.search_space, X_train, y_train,
                             n_trials=args.trials, n_test=len(X_test),
                             space_desc=module.SEARCH_SPACE_DESC)
        log_result(row)
        print(f"{name} tuned: CV F1={row['cv_f1']:.4f}  best params={row['params']}")
    return 0


def run_classification_evaluate(args: argparse.Namespace) -> int:
    """Select the model by CV, evaluate it ONCE on the test set, save the pipeline to artifacts/."""
    import matplotlib
    matplotlib.use("Agg")   # save the plots to files without opening windows
    from src.classification.select_and_save import final_test, select_best

    X_train, X_test, y_train, y_test = _classification_data()
    choice = select_best(n_train=len(X_train))
    print(f"Selected by CV: {choice['model']} (rule: {choice['rule']})")
    report = final_test(choice, X_train, y_train, X_test, y_test)
    print("Test set:", {k: v for k, v in report["test"].items() if k != "confusion_matrix"})
    print("Saved:", report["artifact"])
    return 0


def run_task_command(args: argparse.Namespace) -> int:
    """train / tune / evaluate: dispatch on --task."""
    handlers = {
        ("train", "regression"): run_regression_train,
        ("train", "classification"): run_classification_train,
        ("tune", "classification"): run_classification_tune,
        ("evaluate", "classification"): run_classification_evaluate,
    }
    handler = handlers.get((args.command, args.task))
    if handler is None:
        print(f"Not implemented yet: {args.command} --task {args.task}", file=sys.stderr)
        return 2
    return handler(args)


def run_predict(args: argparse.Namespace) -> int:
    import json

    booking_path = Path(args.booking)
    if not booking_path.is_absolute():
        booking_path = REPO_ROOT / booking_path

    with open(booking_path, encoding="utf-8") as f:
        booking = json.load(f)

    if args.task == "classification":
        from src.inference.predict_classification import predict_cancel   # Farah
        label, probability = predict_cancel(booking)
        print(f"Predicted IsCanceled: {label} (probability of cancellation: {probability:.2%})")
        return 0

    from src.inference.predict import predict_adr
    prediction = predict_adr(booking)
    print(f"Predicted ADR: {prediction:.2f}")
    return 0


def run_app(args: argparse.Namespace) -> int:
    import subprocess

    app_path = REPO_ROOT / "app.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path)])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CSE382 City Hotel project")
    parser.add_argument("--config", default="config.yaml", help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cluster = sub.add_parser("cluster", help="run clustering models")
    p_cluster.add_argument("--algorithm", required=True, choices=[*CLUSTER_DISPATCH, "all"])
    p_cluster.add_argument("--stage", default="baseline", choices=list(CLUSTER_STAGES))
  
    p_cluster.set_defaults(func=run_cluster)

    p_predict = sub.add_parser("predict", help="predict ADR or IsCanceled for one booking")
    p_predict.add_argument("--task", required=True, choices=["regression", "classification"])
    p_predict.add_argument("--booking", required=True, help="path to booking JSON file")
    p_predict.set_defaults(func=run_predict)

    p_train = sub.add_parser("train", help="train baseline or final model")
    p_train.add_argument("--task", required=True, choices=["regression", "classification"])
    p_train.add_argument("--model", default="all", choices=[*CLASSIFICATION_MODELS, "all"])
    p_train.set_defaults(func=run_task_command)

    for command, help_text in [("tune", "Optuna hyperparameter tuning"),
                               ("evaluate", "select by CV, test once, save the pipeline")]:
        p = sub.add_parser(command, help=help_text)
        p.add_argument("--task", required=True, choices=["classification"])
        if command != "evaluate":
            p.add_argument("--model", default="all", choices=[*CLASSIFICATION_MODELS, "all"])
        if command == "tune":
            p.add_argument("--trials", type=int, default=30)
        p.set_defaults(func=run_task_command)

    p_app = sub.add_parser("app", help="launch the unified Streamlit application")
    p_app.set_defaults(func=run_app)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())