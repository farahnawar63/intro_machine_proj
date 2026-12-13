
from src.inference.predict import predict_adr


def test_predict_adr_returns_float():
    booking = {
        "LeadTime": 100,
        "ArrivalDateYear": 2017,
        "ArrivalDateWeekNumber": 25,
        "ArrivalDateDayOfMonth": 15,
        "StaysInWeekendNights": 1,
        "StaysInWeekNights": 3,
        "Adults": 2,
        "Children": 0,
        "Babies": 0,
        "IsRepeatedGuest": 0,
        "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 0,
        "BookingChanges": 0,
        "DaysInWaitingList": 0,
        "RequiredCarParkingSpaces": 0,
        "TotalOfSpecialRequests": 1,
        "ArrivalDateMonth": "July",
        "Meal": "BB",
        "Country": "PRT",
        "MarketSegment": "Online TA",
        "DistributionChannel": "TA/TO",
        "ReservedRoomType": "A",
        "DepositType": "No Deposit",
        "Agent": "9",
        "Company": "Unknown",
        "CustomerType": "Transient"
    }

    result = predict_adr(booking)

    assert isinstance(result, float)
    assert result >= 0
