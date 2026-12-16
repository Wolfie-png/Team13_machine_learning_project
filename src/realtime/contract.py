import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# The answers: never given to any model, only revealed after the booking's arrival
OUTCOME_COLUMNS = ["IsCanceled", "ReservationStatus", "ReservationStatusDate", "ADR"]

# Every result dict the service sends to the live screen has exactly these keys
RESULT_FIELDS = [
    "booking_id", "created_at", "arrival_date",
    "p_cancel", "canceled", "adr_pred", "segment", "segment_name", "latency_ms",
]


def make_booking(booking_id, row):
    """Turn one cleaned H2 row into a booking dict: model inputs + hidden answers."""
    # .item() turns numpy numbers (np.int64) into plain Python numbers
    booking = {
        c: (row[c].item() if hasattr(row[c], "item") else row[c])
        for c in row.index if c not in OUTCOME_COLUMNS
    }

    # The booking was created LeadTime days before arrival
    month = pd.to_datetime(row["ArrivalDateMonth"], format="%B").month
    arrival = date(int(row["ArrivalDateYear"]), month, int(row["ArrivalDateDayOfMonth"]))
    booking["booking_id"] = int(booking_id)
    booking["created_at"] = (arrival - timedelta(days=int(row["LeadTime"]))).isoformat()
    booking["arrival_date"] = arrival.isoformat()

    # Kept for the live accuracy and MAE; the screen shows them only after arrival_date
    booking["actual_canceled"] = int(row["IsCanceled"])
    booking["actual_adr"] = float(row["ADR"])
    return booking


if __name__ == "__main__":
    from preprocessing.classification_loader import load_data

    df = load_data()
    example = make_booking(0, df.iloc[0])
    for key, value in example.items():
        print(f"{key}: {value!r}")
