"""Feature selection for Task C (clustering) on the City Hotel (H2) data.

Analysis point: the moment the booking is made. The baseline uses only values
available at that point, so booking outcomes and later booking events cannot
influence the clusters.

Original source column names are used exactly. Three engineered features are
built in src/preprocessing/clustering_preprocessing.py:
    TotalNights = StaysInWeekendNights + StaysInWeekNights
    TotalGuests = Adults + Children + Babies
    HasPreviousCancellation = (PreviousCancellations > 0).astype(int)
"""

# Numeric (IsRepeatedGuest and HasPreviousCancellation are binary 0/1 flags
# kept on the 0/1 scale without StandardScaler so rare 1s do not become extreme
# outliers in Euclidean distance).
# ADR is a price known at booking time, so it is retained as an input. Its
# availability and timing remain a discussion point for the leakage audit.
CLUSTER_NUMERIC: list[str] = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "ADR",
    "HasPreviousCancellation",
    "IsRepeatedGuest",
]

# Reduced from 6 to 3 categoricals (9 features in total): DistributionChannel,
# Meal and ReservedRoomType were dropped as redundant / low-information (see
# EXCLUDED). On H2 this raised K-Means k=5 silhouette from 0.180 to 0.215.
CLUSTER_CATEGORICAL: list[str] = [
    "MarketSegment",
    "DepositType",
    "CustomerType",
]

# Source columns read only to build TotalNights, TotalGuests and
# HasPreviousCancellation. They are required inputs for preprocessing, but are
# not returned as clustering features themselves.
ENGINEERING_SOURCES: list[str] = [
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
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
    "DistributionChannel": "Redundant with MarketSegment (Groups/Offline/Online TA arrive via TA/TO 97-99% of the time).",
    "Meal": "Low information: about 79% of bookings are BB.",
    "ReservedRoomType": "Mostly room A; remaining signal overlaps with TotalGuests and ADR.",
}


def get_cluster_features() -> dict[str, list[str]]:
    """Return the selected clustering features as {"numeric": [...], "categorical": [...]}."""
    return {
        "numeric": list(CLUSTER_NUMERIC),
        "categorical": list(CLUSTER_CATEGORICAL),
    }
