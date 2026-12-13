import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.classification_loader import load_data
from classification.split_data import split_classification_data
from inference.classification_predict import predict_booking, load_pipeline

df = load_data()
X_train, X_test, y_train, y_test = split_classification_data(df)
sample = X_train.sample(200, random_state=0)  # training rows only

pipe = load_pipeline()
direct = pipe.predict_proba(sample)[:, 1]
via_function = np.array(
    [predict_booking(row.to_dict())["probability"] for _, row in sample.iterrows()]
)
print("Max difference, pipeline vs predict_booking:", np.abs(direct - via_function).max())

row = sample.iloc[0].to_dict()
print("\nLead-time sweep on one real booking:")
for lead in [0, 30, 90, 180, 300, 500]:
    print(lead, predict_booking({**row, "LeadTime": lead})["probability"])

print("\nMarket-segment sweep on the same booking:")
for seg in ["Direct", "Corporate", "Online TA", "Offline TA/TO", "Groups"]:
    print(seg, predict_booking({**row, "MarketSegment": seg})["probability"])

    