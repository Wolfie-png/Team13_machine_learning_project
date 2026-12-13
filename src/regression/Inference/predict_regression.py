"""
Regression inference: predict the ADR (average daily rate) of a NEW booking.

The prediction uses the saved pipeline (artifacts/regression_best.joblib),
which contains the fitted preprocessing AND the model. Nothing is retrained
and nothing is hard-coded.

Use it from the CLI / GUI / web app:

    from inference.predict_regression import predict_adr, get_category_options
    price = predict_adr({"LeadTime": 30, "ArrivalDateYear": 2017, ...})

Try it from the command line:
    py inference/predict_regression.py
"""

import sys
from pathlib import Path
import joblib
import pandas as pd

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
if str(REGRESSION_ROOT) not in sys.path:
    sys.path.insert(0, str(REGRESSION_ROOT))
from preprocessing.preprocessing_Hla1 import prepare_features

MODEL_PATH = REGRESSION_ROOT / "artifacts" / "regression_best.joblib"

# The raw booking-time information the model needs (TotalNights is
# calculated automatically by prepare_features).
INPUT_COLUMNS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies",
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]

CATEGORICAL_COLUMNS = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "DepositType",
    "Agent", "CustomerType",
]

EXAMPLE_BOOKING = {
    "LeadTime": 45, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July",
    "ArrivalDateWeekNumber": 27, "ArrivalDateDayOfMonth": 8,
    "StaysInWeekendNights": 2, "StaysInWeekNights": 3,
    "Adults": 2, "Children": 1, "Babies": 0,
    "Meal": "BB", "Country": "PRT", "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0, "PreviousCancellations": 0,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A", "DepositType": "No Deposit", "Agent": "9",
    "CustomerType": "Transient",
    "RequiredCarParkingSpaces": 0, "TotalOfSpecialRequests": 1,
}

_model = None


def load_model():
    """Load the saved pipeline once and reuse it."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"{MODEL_PATH} not found. Run the tuning scripts and then "
                f"Evaluation/final_evaluation_regression.py to create it."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_adr(booking):
    """Predict ADR for one booking (a dictionary with the INPUT_COLUMNS)."""
    missing = [c for c in INPUT_COLUMNS if c not in booking]
    if missing:
        raise ValueError(f"Missing booking information: {missing}")

    row = pd.DataFrame([{c: booking[c] for c in INPUT_COLUMNS}])
    row = prepare_features(row)           # same preparation as in training

    prediction = float(load_model().predict(row)[0])

    # A price cannot be negative.
    return round(max(prediction, 0.0), 2)


def get_category_options():
    """Allowed values of each categorical column (for dropdowns in an app)."""
    X_train = pd.read_csv(REGRESSION_ROOT / "X_train.csv")
    X_train = prepare_features(X_train)
    return {
        column: sorted(X_train[column].dropna().astype(str).unique())
        for column in CATEGORICAL_COLUMNS
    }


if __name__ == "__main__":
    print("Example booking:")
    for key, value in EXAMPLE_BOOKING.items():
        print(f"  {key}: {value}")

    print("\nPredicted ADR for the example booking:",
          predict_adr(EXAMPLE_BOOKING))

    # Compare with real bookings from the test set, if available.
    test_path = REGRESSION_ROOT / "X_test.csv"
    if test_path.exists():
        X_test = pd.read_csv(test_path).head(3)
        y_test = pd.read_csv(REGRESSION_ROOT / "y_test.csv").squeeze("columns").head(3)
        print("\nThree real bookings (predicted vs actual):")
        for i in range(3):
            booking = X_test.iloc[i].to_dict()
            print(f"  predicted {predict_adr(booking):7.2f}   "
                  f"actual {y_test.iloc[i]:7.2f}")