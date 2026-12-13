
# Target variable
TARGET = "IsCanceled"

# Features provisionally available at booking creation
FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "ReservedRoomType",
    "CustomerType",
    "Agent",
    "Company",
]

# Features excluded because of potential data leakage
LEAKAGE_FEATURES = [
    "AssignedRoomType",
    "BookingChanges",
    "DaysInWaitingList",
    "ReservationStatus",
    "ReservationStatusDate",
]

# Decided after checking cancellation rate per value on H2.csv
KEEP_AFTER_REVIEW = [
    "Agent",                     # real signal, known at booking time
    "Company",                   # known at booking (corporate deal); NULL 42.7% vs company 21.3% cancel
]

DROPPED_AFTER_REVIEW = [
    "RequiredCarParkingSpaces",  # 0% cancellations when >=1 space -> leaks outcome
    "ADR",                       # almost no difference between classes
    "DepositType",               # Non Refund cancels 99.8% -> likely set from outcome
    "TotalOfSpecialRequests",    # requests can be added after booking; timing can't be verified
]
