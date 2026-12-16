from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REG_DIR = ROOT / "outputs" / "regression"
RESULTS_PATH = REG_DIR / "results_regression.csv"
SELECTION_PATH = REG_DIR / "model_selection.txt"

COLUMNS = ["Model", "MAE", "MSE", "RMSE", "R2", "Stage"]
MODELS = ["Ridge", "Random Forest", "XGBoost"]
METRICS = ["MAE", "MSE", "RMSE", "R2"]


@pytest.fixture
def results():
    assert RESULTS_PATH.exists(), "results_regression.csv is missing"
    return pd.read_csv(RESULTS_PATH)


def test_results_columns(results):
    for col in COLUMNS:
        assert col in results.columns


def test_params_and_training_time_are_filled(results):
    assert results["BestParams"].notna().all()
    assert (results["TrainTimeSec"] > 0).all()


def test_every_model_has_baseline_and_tuned(results):
    for model in MODELS:
        stages = results.loc[results["Model"] == model, "Stage"].tolist()
        assert "Baseline" in stages, f"{model} has no Baseline row"
        assert "Tuned" in stages, f"{model} has no Tuned row"


def test_stage_names_and_no_duplicates(results):
    # "Test" is allowed for the final test row
    assert set(results["Stage"]) <= {"Baseline", "Tuned", "Test"}

    # Each model should appear once per stage
    assert not results.duplicated(subset=["Model", "Stage"]).any()


def test_metric_values_make_sense(results):
    assert results[METRICS].notna().all().all()

    assert (results["MAE"] > 0).all()
    assert (results["MSE"] > 0).all()
    assert ((results["R2"] > 0) & (results["R2"] <= 1)).all()

    # MAE is never bigger than RMSE
    assert (results["MAE"] <= results["RMSE"]).all()

    # RMSE is the mean over 5 folds, so it can only be equal or a little
    # lower than sqrt(mean MSE). Small extra room for rounding in the CSV.
    assert (results["RMSE"] <= np.sqrt(results["MSE"]) + 0.01).all()


def test_tuning_does_not_make_models_worse(results):
    for model in MODELS:
        rows = results[results["Model"] == model].set_index("Stage")
        assert rows.loc["Tuned", "RMSE"] <= rows.loc["Baseline", "RMSE"]


def test_selected_model_matches_note(results):
    # The model with the lowest tuned CV RMSE should be the one in the note
    tuned = results[results["Stage"] == "Tuned"]
    best = tuned.loc[tuned["RMSE"].idxmin(), "Model"]

    note = SELECTION_PATH.read_text()
    assert f"Selected Model: {best}" in note