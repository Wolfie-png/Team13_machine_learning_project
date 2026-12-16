import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from realtime.regression_link import REGRESSION_ROOT, INPUT_COLUMNS, prepare_features
from preprocessing.classification_loader import load_data
from classification.split_data import split_classification_data
from realtime.contract import make_booking


def test_bookings():
    """Bookings in BOTH the classification and the regression test sets, oldest first."""
    df = load_data()
    _, X_test, _, _ = split_classification_data(df)

    # Regression saved its test rows without row numbers, so we find them by
    # their features: the split keeps identical feature rows on the same side
    reg_features = prepare_features(df[INPUT_COLUMNS])
    reg_test = prepare_features(pd.read_csv(REGRESSION_ROOT / "X_test.csv"))[reg_features.columns]
    in_reg_test = pd.util.hash_pandas_object(reg_features, index=False).isin(
        pd.util.hash_pandas_object(reg_test, index=False)
    )

    keep = df.index.isin(X_test.index) & in_reg_test.to_numpy()
    bookings = [make_booking(i, df.loc[i]) for i in df.index[keep]]

    # Replay in the order the bookings were made, not the order they arrive
    return sorted(bookings, key=lambda b: b["created_at"])


def stream(bookings, per_second=5):
    """Yield one booking at a time, like new bookings coming in."""
    for booking in bookings:
        yield booking
        time.sleep(1 / per_second)


if __name__ == "__main__":
    bookings = test_bookings()
    print("Bookings in both test sets:", len(bookings))
    for b in stream(bookings[:5], per_second=2):
        print(b["booking_id"], b["created_at"], "->", b["arrival_date"], b["MarketSegment"])
