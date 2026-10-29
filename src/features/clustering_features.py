"""Feature selection for Task C (clustering) on the City Hotel (H2) data.

Analysis point: the moment the booking is made. The baseline uses only values
available at that point, so booking outcomes and later booking events cannot
influence the clusters.

Original source column names are used exactly. Two engineered features are
built in src/preprocessing/clustering_preprocessing.py:
    TotalNights = StaysInWeekendNights + StaysInWeekNights
    TotalGuests = Adults + Children + Babies
"""

# Numeric (IsRepeatedGuest is binary 0/1 and is treated as numeric).
# ADR is a price known at booking time, so it is retained as an input. Its
# availability and timing remain a discussion point for the leakage audit.
CLUSTER_NUMERIC: list[str] = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "ADR",
    "PreviousCancellations",
    "IsRepeatedGuest",
]

CLUSTER_CATEGORICAL: list[str] = [
    "MarketSegment",
    "DistributionChannel",
    "DepositType",
    "CustomerType",
    "Meal",
    "ReservedRoomType",
]

# Source columns read only to build TotalNights and TotalGuests. They are
# required inputs for preprocessing, but are not returned as clustering
# features themselves.
ENGINEERING_SOURCES: list[str] = [
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
]

# column -> reason it is NOT used for clustering
EXCLUDED: dict[str, str] = {
    "IsCanceled": "Outcome of the booking (future information).",
    "ReservationStatus": "Final status of the booking (outcome/future information).",
    "ReservationStatusDate": "Date the final status was set (outcome/future information).",
    "AssignedRoomType": "Set after booking time.",
    "BookingChanges": "Set after booking time.",
    "DaysInWaitingList": "Set after booking time.",
    "Country": "High-cardinality identifier.",
    "Agent": "High-cardinality identifier.",
    "Company": "High-cardinality identifier.",
    "ArrivalDateYear": "Kept out of the baseline; possible seasonality extension.",
    "ArrivalDateMonth": "Kept out of the baseline; possible seasonality extension.",
    "ArrivalDateWeekNumber": "Kept out of the baseline; possible seasonality extension.",
    "ArrivalDateDayOfMonth": "Kept out of the baseline; possible seasonality extension.",
    "RequiredCarParkingSpaces": "May only be known after booking.",
    "TotalOfSpecialRequests": "May only be known after booking.",
    "PreviousBookingsNotCanceled": "Redundant with IsRepeatedGuest.",
}


def get_cluster_features() -> dict[str, list[str]]:
    """Return the selected clustering features as {"numeric": [...], "categorical": [...]}."""
    return {
        "numeric": list(CLUSTER_NUMERIC),
        "categorical": list(CLUSTER_CATEGORICAL),
    }
