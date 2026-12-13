
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "xgboost_tuned.joblib"

_model = None


def load_model():
    """Load the saved XGBoost pipeline once."""
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )
        _model = joblib.load(MODEL_PATH)

    return _model


def predict_adr(booking) -> float:
    """Predict ADR for one booking."""
    model = load_model()

    # Convert booking information into a one-row DataFrame
    if isinstance(booking, dict):
        booking = pd.DataFrame([booking])
    elif isinstance(booking, pd.Series):
        booking = booking.to_frame().T
    elif not isinstance(booking, pd.DataFrame):
        raise TypeError(
            "booking must be a dictionary, Series, or DataFrame"
        )

    prediction = model.predict(booking)

    return float(prediction[0])
