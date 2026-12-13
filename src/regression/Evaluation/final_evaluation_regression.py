"""
FINAL REGRESSION EVALUATION (run this ONCE, after all tuning is finished)

What this script does:
  1. Chooses the deployed regression model using the CROSS-VALIDATION results
     only (the test set plays no part in the choice).
  2. Evaluates every tuned model on the held-out test set, one time.
  3. Saves the chosen model as artifacts/regression_best.joblib.

Why the test set was untouched until now:
  Everything before this script (preprocessing choices, model choice,
  hyperparameter tuning) used only the training data with cross-validation.
  The test set is used exactly once, here, so its score is an honest estimate
  of how the model behaves on bookings it has never seen.
  Do NOT rerun this script to tweak the models. If you change a model, the
  test result is no longer an honest estimate.

Run from anywhere:
    py Evaluation/final_evaluation_regression.py
"""

import sys
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
if str(REGRESSION_ROOT) not in sys.path:
    sys.path.insert(0, str(REGRESSION_ROOT))
from preprocessing.preprocessing_Hla1 import prepare_features

RESULTS_DIR = REGRESSION_ROOT / "results"
ARTIFACTS_DIR = REGRESSION_ROOT / "artifacts"

# Selection rule (decided BEFORE looking at test results):
SELECTION_CRITERION = "lowest mean cross-validated RMSE among the tuned models"


# ============================================================
# 1. COLLECT THE TUNED CROSS-VALIDATION RESULTS (all teammates)
# ============================================================

tuned_files = [
    RESULTS_DIR / "tuned_regression_results_fatema.csv",
    RESULTS_DIR / "tuned_regression_hla_results.csv",
]

tables = [pd.read_csv(path) for path in tuned_files if path.exists()]
cv_table = pd.concat(tables, ignore_index=True)
cv_table = cv_table[["Model", "RMSE Mean", "MAE Mean", "R2 Mean"]]
cv_table = cv_table.rename(columns={
    "RMSE Mean": "CV RMSE", "MAE Mean": "CV MAE", "R2 Mean": "CV R2"
})

print("--- TUNED MODELS (cross-validation on training data) ---")
print(cv_table.sort_values("CV RMSE").round(4).to_string(index=False))


# ============================================================
# 2. CHOOSE THE DEPLOYED MODEL (cross-validation only)
# ============================================================

selected_model = cv_table.sort_values("CV RMSE").iloc[0]["Model"]

print("\nSelection criterion:", SELECTION_CRITERION)
print("Selected model     :", selected_model)


# ============================================================
# 3. LOAD THE TEST SET (used here for the first and only time)
# ============================================================

X_test = pd.read_csv(REGRESSION_ROOT / "X_test.csv")
y_test = pd.read_csv(REGRESSION_ROOT / "y_test.csv").squeeze("columns")

X_test = prepare_features(X_test)

print("\n--- TEST SET ---")
print("X_test shape:", X_test.shape)


# ============================================================
# 4. EVALUATE EVERY TUNED MODEL ON THE TEST SET
# ============================================================

def artifact_path(model_name):
    # Same naming rule as the tuning scripts.
    safe_name = model_name.split(" (")[0].lower().replace(" ", "_")
    return ARTIFACTS_DIR / f"regression_{safe_name}_tuned.joblib"


rows = []

for _, row in cv_table.iterrows():
    model_name = row["Model"]
    path = artifact_path(model_name)

    if not path.exists():
        print(f"\nSkipping {model_name}: {path.name} not found "
              f"(run its tuning script first).")
        continue

    pipeline = joblib.load(path)
    predictions = pipeline.predict(X_test)

    mse = mean_squared_error(y_test, predictions)

    rows.append({
        "Model": model_name,
        "CV RMSE": row["CV RMSE"],
        "Test MAE": mean_absolute_error(y_test, predictions),
        "Test MSE": mse,
        "Test RMSE": np.sqrt(mse),
        "Test R2": r2_score(y_test, predictions),
        "Selected": model_name == selected_model,
    })

final_df = pd.DataFrame(rows).sort_values("Test RMSE")
final_df["Gap (Test - CV RMSE)"] = final_df["Test RMSE"] - final_df["CV RMSE"]

print("\n" + "=" * 90)
print("FINAL TEST-SET RESULTS (tuned models)")
print("=" * 90)
print(final_df.round(4).to_string(index=False))

RESULTS_DIR.mkdir(exist_ok=True)
final_df.to_csv(RESULTS_DIR / "final_test_results_regression.csv", index=False)
print("\nSaved: results/final_test_results_regression.csv")


# ============================================================
# 5. SAVE THE DEPLOYED MODEL
# ============================================================

selected_path = artifact_path(selected_model)

if selected_path.exists():
    shutil.copy(selected_path, ARTIFACTS_DIR / "regression_best.joblib")

    chosen = final_df[final_df["Model"] == selected_model].iloc[0]
    summary = {
        "selected_model": selected_model,
        "selection_criterion": SELECTION_CRITERION,
        "cv_rmse": float(chosen["CV RMSE"]),
        "test_mae": float(chosen["Test MAE"]),
        "test_rmse": float(chosen["Test RMSE"]),
        "test_r2": float(chosen["Test R2"]),
        "artifact": "artifacts/regression_best.joblib",
    }
    (RESULTS_DIR / "selected_regression_model.json").write_text(
        json.dumps(summary, indent=2)
    )
    print("Saved: artifacts/regression_best.joblib")
    print("Saved: results/selected_regression_model.json")
else:
    print(f"\nThe selected model's file {selected_path.name} is missing, "
          f"so regression_best.joblib was not created.")