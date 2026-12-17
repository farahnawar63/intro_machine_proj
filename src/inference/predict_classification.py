from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "classification_best.joblib"

_model = None


def load_model():
    
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )
        _model = joblib.load(MODEL_PATH)

    return _model


def predict_cancel(booking) -> tuple[int, float]:
    model = load_model()
    if isinstance(booking, dict):
        booking_df = pd.DataFrame([booking])
    elif isinstance(booking, pd.Series):
        booking_df = booking.to_frame().T
    elif isinstance(booking, pd.DataFrame):
        booking_df = booking.copy()
    else:
        raise TypeError(
            "booking must be a dictionary, Series, or DataFrame"
        )

    prediction = int(model.predict(booking_df)[0])

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(booking_df)[0][1])
    else:
        probability = float(prediction)

    return prediction, probability