
import pandas as pd

from src.preprocessing.clean import clean_data, regression_rows


def make_booking(**updates):
    booking = {
        "Agent": "9",
        "Company": "123",
        "Country": "PRT",
        "Children": 0,
        "Adults": 2,
        "Babies": 0,
        "StaysInWeekendNights": 1,
        "StaysInWeekNights": 2,
        "ADR": 120.0,
        "IsCanceled": 0,
        "ReservationStatusDate": "2017-07-15",
        "ArrivalDateMonth": "July",
        "Meal": "BB",
        "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO",
        "ReservedRoomType": "A",
        "AssignedRoomType": "A",
        "DepositType": "No Deposit",
        "CustomerType": "Transient",
        "ReservationStatus": "Check-Out",
    }
    booking.update(updates)
    return booking


def test_clean_data():
    raw = pd.DataFrame([
        make_booking(
            Agent=" 9 ",
            Company=" NULL ",
            Country=None,
            Children=None
        ),
        make_booking(Adults=0, Children=0, Babies=0),
        make_booking(StaysInWeekendNights=0, StaysInWeekNights=0, ADR=0)
    ])

    cleaned, log = clean_data(raw, drop_duplicates=False)

    # Original data must not be modified
    assert raw["Agent"].iloc[0] == " 9 "

    # Whitespace and missing values are handled
    assert cleaned["Agent"].iloc[0] == "9"
    assert cleaned["Company"].iloc[0] == "Unknown"
    assert cleaned["Country"].iloc[0] == "Unknown"
    assert cleaned["Children"].iloc[0] == 0

    # Zero-guest booking is removed
    assert len(cleaned) == 2

    # Zero-night booking is kept and flagged
    assert cleaned["ZeroNights"].iloc[1] == 1

    # Cleaning log is generated
    assert len(log.steps) > 0


def test_regression_rows():
    df = pd.DataFrame({
        "ADR": [120.0, 0.0, 1500.0]
    })

    result, log = regression_rows(df)

    # Only valid ADR remains
    assert result["ADR"].tolist() == [120.0]
    assert len(log.steps) == 2
