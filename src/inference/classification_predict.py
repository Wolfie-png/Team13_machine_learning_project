import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from classification.features import FEATURES

PIPELINE_PATH = PROJECT_ROOT / "artifacts" / "classification_final_pipeline.joblib"
_pipeline = None


def load_pipeline():
    global _pipeline
    if _pipeline is None:
        if not PIPELINE_PATH.exists():
            raise FileNotFoundError(
                f"{PIPELINE_PATH} not found. Run: python src/classification/final_model.py"
            )
        _pipeline = joblib.load(PIPELINE_PATH)
    return _pipeline


def _clean(column, value):
    # Same cleaning as training: strip spaces; no agent/company is the string "NULL"
    if column in ("Agent", "Company"):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return "NULL"
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(value).strip()
    if isinstance(value, str):
        return value.strip()
    return value


def predict_booking(booking, threshold=0.5):
    missing = [c for c in FEATURES if c not in booking]
    if missing:
        raise ValueError(f"Missing booking fields: {missing}")
    row = {c: _clean(c, booking.get(c)) for c in FEATURES}
    df = pd.DataFrame([row], columns=FEATURES)
    probability = float(load_pipeline().predict_proba(df)[0, 1])
    return {
        "canceled": int(probability >= threshold),
        "probability": round(probability, 4),
        "threshold": threshold,
    }


if __name__ == "__main__":
    example = {
        "LeadTime": 2, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July",
        "ArrivalDateWeekNumber": 27, "ArrivalDateDayOfMonth": 8,
        "StaysInWeekendNights": 2, "StaysInWeekNights": 3,
        "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
        "MarketSegment": "Corporate", "DistributionChannel": "TA/TO",
        "IsRepeatedGuest": 0, "PreviousCancellations": 0,
        "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A",
        "CustomerType": "Transient", "Agent": "9", "Company": "NULL",
    }
    print(predict_booking(example))