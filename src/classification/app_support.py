import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.classification_loader import load_data
from classification.preprocessing import NUMERICAL_FEATURES, CATEGORICAL_FEATURES

OUT = PROJECT_ROOT / "outputs"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

df = load_data()

# ---- 1. Allowed values for the prediction form ----
options = {"numeric": {}, "categorical": {}}
for col in NUMERICAL_FEATURES:
    s = df[col].dropna()
    cast = int if (s % 1 == 0).all() else float
    options["numeric"][col] = {"min": cast(s.min()), "max": cast(s.max()), "default": cast(s.median())}

for col in CATEGORICAL_FEATURES:
    counts = df[col].dropna().astype(str).str.strip().value_counts()
    values = [v for v, n in counts.items() if n >= 50]   # same 50-row rule as the encoder
    if col == "ArrivalDateMonth":
        values = sorted(values, key=MONTHS.index)
    options["categorical"][col] = {"values": values, "default": str(counts.index[0])}

(OUT / "classification_app_options.json").write_text(json.dumps(options, indent=2), encoding="utf-8")

# ---- 2. Tuning summary (numbers copied from outputs/classification_tuning_log.txt) ----
tuning = {
    "optimized_metric": "F1 (5-fold StratifiedGroupKFold on the training set)",
    "selected_model": "XGBoost (tuned)",
    "selection_rule": "highest CV F1, ties broken by ROC-AUC, then training cost",
    "models": {
        "Logistic Regression": {
            "method": "Full grid", "trials": 10, "best_cv_f1": 0.7276, "tuning_seconds": 86,
            "search_space": {"C": [0.01, 0.1, 1, 10, 100], "class_weight": [None, "balanced"]},
            "best_params": {"C": 0.1, "class_weight": "balanced"},
        },
        "Random Forest": {
            "method": "Optuna (TPE, seed 42)", "trials": 20, "best_cv_f1": 0.7723, "tuning_seconds": 26754,
            "search_space": {"n_estimators": [100, 200, 300], "max_depth": [10, 20, 30, None],
                             "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.3, 0.5]},
            "best_params": {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 1, "max_features": 0.5},
        },
        "XGBoost": {
            "method": "Optuna (TPE, seed 42)", "trials": 25, "best_cv_f1": 0.7723, "tuning_seconds": 907,
            "search_space": {"n_estimators": [100, 200, 300, 500], "max_depth": [3, 5, 7, 9],
                             "learning_rate": [0.03, 0.05, 0.1, 0.2], "subsample": [0.7, 0.85, 1.0],
                             "colsample_bytree": [0.7, 0.85, 1.0], "min_child_weight": [1, 3, 5]},
            "best_params": {"n_estimators": 500, "max_depth": 9, "learning_rate": 0.03,
                            "subsample": 1.0, "colsample_bytree": 0.7, "min_child_weight": 1},
        },
    },
}
(OUT / "classification_tuning_summary.json").write_text(json.dumps(tuning, indent=2), encoding="utf-8")

print("Numeric fields:", len(options["numeric"]), "| Categorical fields:", len(options["categorical"]))
for col, info in options["categorical"].items():
    print(col, "->", len(info["values"]), "values, default", info["default"])
print("Saved two JSON files to", OUT)