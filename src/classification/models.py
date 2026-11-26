import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.classification_loader import load_data
from classification.split_data import split_classification_data
from classification.preprocessing import build_preprocessor

RANDOM_STATE = 42
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]


def get_training_setup():
    df = load_data()
    X_train, X_test, y_train, y_test = split_classification_data(df)
    groups = pd.util.hash_pandas_object(X_train, index=False)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return X_train, y_train, groups, cv


def make_pipeline(model):
    return Pipeline([("preprocessor", build_preprocessor()), ("classifier", model)])


def evaluate_cv(name, model, X_train, y_train, groups, cv):
    pipe = make_pipeline(model)

    start = time.time()
    scores = cross_validate(
        pipe, X_train, y_train, groups=groups, cv=cv, scoring=METRICS, n_jobs=1
    )
    elapsed = time.time() - start

    print(f"\n===== {name} (CV on training set) =====")
    for m in METRICS:
        v = scores[f"test_{m}"]
        print(f"{m}: {v.mean():.4f} (std: {v.std():.4f})")
    print(f"Time: {elapsed:.1f} s")

    preds = cross_val_predict(pipe, X_train, y_train, groups=groups, cv=cv, n_jobs=1)
    print("Out-of-fold confusion matrix:")
    print(confusion_matrix(y_train, preds))


if __name__ == "__main__":
    X_train, y_train, groups, cv = get_training_setup()

    # Random Forest baseline: default settings, no tuning
        # evaluate_cv(
    #     "Random Forest baseline",
    #     RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    #     X_train, y_train, groups, cv,
    # )

    
    # XGBoost baseline: default settings, no tuning
    evaluate_cv(
        "XGBoost baseline",
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
        X_train, y_train, groups, cv,
    )