import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.classification_loader import load_data
from classification.split_data import split_classification_data
from classification.models import make_pipeline, RANDOM_STATE

# Best settings found by Optuna (25 trials, optimized F1, CV on the training set only)
FINAL_PARAMS = {
    "n_estimators": 500,
    "max_depth": 9,
    "learning_rate": 0.03,
    "subsample": 1.0,
    "colsample_bytree": 0.7,
    "min_child_weight": 1,
}

OUTPUTS = PROJECT_ROOT / "outputs"
ARTIFACTS = PROJECT_ROOT / "artifacts"
RESULTS_FILE = OUTPUTS / "classification_test_results.txt"

if RESULTS_FILE.exists() and "--force" not in sys.argv:
    sys.exit("The test set was already used once. Not running again (use --force only if you must).")

df = load_data()
X_train, X_test, y_train, y_test = split_classification_data(df)

model = XGBClassifier(
    random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1, **FINAL_PARAMS
)
pipe = make_pipeline(model)

start = time.time()
pipe.fit(X_train, y_train)
fit_time = time.time() - start

proba = pipe.predict_proba(X_test)[:, 1]
pred = (proba >= 0.5).astype(int)
cm = confusion_matrix(y_test, pred)

lines = [
    "Final model: XGBoost (tuned with Optuna), evaluated ONCE on the held-out test set",
    f"Train rows: {len(X_train)} | Test rows: {len(X_test)}",
    f"Training time (full train set): {fit_time:.1f} s",
    f"accuracy: {accuracy_score(y_test, pred):.4f}",
    f"precision: {precision_score(y_test, pred):.4f}",
    f"recall: {recall_score(y_test, pred):.4f}",
    f"f1: {f1_score(y_test, pred):.4f}",
    f"roc_auc: {roc_auc_score(y_test, proba):.4f}",
    f"average_precision (PR-AUC): {average_precision_score(y_test, proba):.4f}",
    f"confusion matrix [[TN, FP], [FN, TP]]: {cm.tolist()}",
    f"params: {FINAL_PARAMS}",
]
print("\n".join(lines))

OUTPUTS.mkdir(exist_ok=True)
ARTIFACTS.mkdir(exist_ok=True)
RESULTS_FILE.write_text("\n".join(lines), encoding="utf-8")

RocCurveDisplay.from_predictions(y_test, proba)
plt.title("Final XGBoost: ROC curve on the test set")
plt.tight_layout()
plt.savefig(OUTPUTS / "classification_test_roc.png", dpi=150)
plt.close()

joblib.dump(pipe, ARTIFACTS / "classification_final_pipeline.joblib")
print("Saved pipeline to", ARTIFACTS / "classification_final_pipeline.joblib")