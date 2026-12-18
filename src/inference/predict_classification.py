
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "artifacts" / "classification_best.joblib"

_model = None


DEFAULTS = {
    "LeadTime": 30,
    "ArrivalDateYear": 2016,
    "ArrivalDateMonth": "July",
    "ArrivalDateWeekNumber": 28,
    "ArrivalDateDayOfMonth": 15,
    "StaysInWeekendNights": 1,
    "StaysInWeekNights": 2,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "Meal": "BB",
    "Country": "PRT",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A",
    "BookingChanges": 0,
    "DepositType": "No Deposit",
    "Agent": "Unknown",
    "Company": "Unknown",
    "DaysInWaitingList": 0,
    "CustomerType": "Transient",
    "ADR": 100.0,
    "RequiredCarParkingSpaces": 0,
    "TotalOfSpecialRequests": 0,
}


def load_model():
    """Load the saved classification pipeline once."""
    global _model

    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)

    return _model


def _complete(df: pd.DataFrame) -> pd.DataFrame:
    """Add any missing raw column with its default value."""
    df = df.copy()
    for col, value in DEFAULTS.items():
        if col not in df.columns:
            df[col] = value
    if "AssignedRoomType" not in df.columns:
        df["AssignedRoomType"] = df["ReservedRoomType"]
    return df


def predict_cancel(booking) -> tuple[int, float]:
    """Return (IsCanceled label, probability of cancellation) for one booking."""
    model = load_model()
    if isinstance(booking, dict):
        booking_df = pd.DataFrame([booking])
    elif isinstance(booking, pd.Series):
        booking_df = booking.to_frame().T
    elif isinstance(booking, pd.DataFrame):
        booking_df = booking.copy()
    else:
        raise TypeError("booking must be a dictionary, Series, or DataFrame")

    booking_df = _complete(booking_df)

    prediction = int(model.predict(booking_df)[0])

    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(booking_df)[0][1])
    else:
        probability = float(prediction)

    return prediction, probability
