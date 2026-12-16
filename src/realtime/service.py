import csv
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from realtime.regression_link import MODEL_PATH as REGRESSION_MODEL, load_model as load_regression_model, predict_adr
from inference.classification_predict import PIPELINE_PATH as CLASSIFICATION_MODEL
from inference.classification_predict import load_pipeline, predict_booking
from realtime.contract import RESULT_FIELDS
from realtime.stream import stream, test_bookings

LOG_FILE = PROJECT_ROOT / "outputs" / "realtime" / "predictions_log.csv"

# Rana's clustering part plugs in here once it exists
try:
    from realtime.clusterer import assign_cluster
except ImportError:
    assign_cluster = None

# A model that isn't saved yet is skipped: its result fields stay empty
READY = {
    "classification": CLASSIFICATION_MODEL.exists(),
    "regression": REGRESSION_MODEL.exists(),
    "clustering": assign_cluster is not None,
}


def warm_up():
    """Load every saved model once, so no booking pays the loading time."""
    for task, ready in READY.items():
        if not ready:
            print(f"WARNING: {task} model not ready, its predictions will be empty")
    if READY["classification"]:
        load_pipeline()
    if READY["regression"]:
        load_regression_model()


def predict(booking):
    """Score one booking with all ready models and time it."""
    start = time.perf_counter()
    result = {field: None for field in RESULT_FIELDS}
    result["booking_id"] = booking["booking_id"]
    result["created_at"] = booking["created_at"]
    result["arrival_date"] = booking["arrival_date"]

    if READY["classification"]:
        cls = predict_booking(booking)
        result["p_cancel"] = cls["probability"]
        result["canceled"] = cls["canceled"]
    if READY["regression"]:
        result["adr_pred"] = predict_adr(booking)
    if READY["clustering"]:
        result.update(assign_cluster(booking))

    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return result


def log(result):
    """Append one result to the CSV log, writing the header the first time."""
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_file = not LOG_FILE.exists()
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(result)


if __name__ == "__main__":
    warm_up()
    for booking in stream(test_bookings()[:20], per_second=5):
        result = predict(booking)
        log(result)
        print(result)
    print("Log:", LOG_FILE)
