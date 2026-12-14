import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.preprocessing.regression_pipeline import (
    DROP_COLS,
    RAW_INPUT_COLUMNS,
    FeatureAdder,
    build_regression_pipeline,
    split_xy,
)


def make_booking(**updates):
    booking = {
        "LeadTime": 30,
        "ArrivalDateYear": 2016,
        "ArrivalDateMonth": "July",
        "ArrivalDateWeekNumber": 28,
        "ArrivalDateDayOfMonth": 10,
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
        "AssignedRoomType": "A",
        "BookingChanges": 0,
        "DepositType": "No Deposit",
        "Agent": "9",
        "Company": "Unknown",
        "DaysInWaitingList": 0,
        "CustomerType": "Transient",
        "RequiredCarParkingSpaces": 0,
        "TotalOfSpecialRequests": 1,
        "IsCanceled": 0,
        "ReservationStatus": "Check-Out",
        "ReservationStatusDate": "2016-07-13",
        "ZeroNights": 0,
        "ADR": 100.0,
    }
    booking.update(updates)
    return booking


def make_data(n=60):
    # Small temporary dataset where bigger rooms and more guests cost more
    rng = np.random.default_rng(42)
    rows = []
    for i in range(n):
        room = ["A", "D", "F"][i % 3]
        adults = int(rng.integers(1, 4))
        adr = 80 + 30 * ["A", "D", "F"].index(room) + 10 * adults
        rows.append(make_booking(
            ReservedRoomType=room,
            Adults=adults,
            LeadTime=int(rng.integers(0, 200)),
            ADR=adr + rng.normal(0, 3),
        ))
    return pd.DataFrame(rows)


def test_split_xy_drops_leaky_columns():
    X, y = split_xy(make_data())

    # Target and leaky columns must not be in the features
    for col in DROP_COLS:
        assert col not in X.columns

    # Every column the model needs is still there
    for col in RAW_INPUT_COLUMNS:
        assert col in X.columns

    assert y.name == "ADR"
    assert len(X) == len(y)


def test_feature_adder_builds_derived_columns():
    X = pd.DataFrame([
        make_booking(StaysInWeekendNights=2, StaysInWeekNights=3,
                     Adults=2, Children=None, Babies=1,
                     Company="45", Country=None),
        make_booking(StaysInWeekendNights=0, StaysInWeekNights=0),
    ])

    out = FeatureAdder().fit_transform(X)

    assert out["TotalNights"].tolist() == [5, 0]
    assert out["TotalGuests"].iloc[0] == 3      # empty Children value counted as 0
    assert out["ZeroNights"].tolist() == [0, 1]
    assert out["HasCompany"].tolist() == [1, 0]
    assert out["Country"].iloc[0] == "Unknown"

    # Leaky columns are removed here too
    assert "AssignedRoomType" not in out.columns
    assert "ADR" not in out.columns


def test_feature_adder_missing_column_error():
    X = pd.DataFrame([make_booking()]).drop(columns=["LeadTime"])

    with pytest.raises(ValueError):
        FeatureAdder().fit_transform(X)


def test_scale_option():
    scaled = build_regression_pipeline(Ridge(), scale=True)
    not_scaled = build_regression_pipeline(Ridge(), scale=False)

    def num_steps(pipe):
        encode = pipe.named_steps["prep"].named_steps["encode"]
        num_pipe = dict((name, p) for name, p, _ in encode.transformers)["num"]
        return list(num_pipe.named_steps)

    assert "scale" in num_steps(scaled)
    assert "scale" not in num_steps(not_scaled)


def test_pipeline_fits_and_predicts_adr():
    X, y = split_xy(make_data())
    pipe = build_regression_pipeline(Ridge(alpha=1.0), scale=True)
    pipe.fit(X, y)

    pred = pipe.predict(X)

    # One prediction per row, in normal ADR units (not log scale)
    assert len(pred) == len(X)
    assert (pred > 0).all()
    assert 50 < pred.mean() < 250

    # A bigger room should get a higher predicted price
    small = pd.DataFrame([make_booking(ReservedRoomType="A")])
    big = pd.DataFrame([make_booking(ReservedRoomType="F")])
    assert pipe.predict(big)[0] > pipe.predict(small)[0]


def test_pipeline_handles_new_category():
    X, y = split_xy(make_data())
    pipe = build_regression_pipeline(Ridge(), scale=True).fit(X, y)

    # A country never seen in training should not crash the model
    new = pd.DataFrame([make_booking(Country="XYZ")])
    assert pipe.predict(new)[0] > 0


def test_leaky_column_does_not_change_prediction():
    X, y = split_xy(make_data())
    pipe = build_regression_pipeline(Ridge(), scale=True).fit(X, y)

    # AssignedRoomType is only known at check-in, so it must be ignored
    a = pd.DataFrame([make_booking(AssignedRoomType="A")])
    b = pd.DataFrame([make_booking(AssignedRoomType="F")])
    assert pipe.predict(a)[0] == pipe.predict(b)[0]