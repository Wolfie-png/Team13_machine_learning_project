import sys #allows us to interact with Python's system settings.
from pathlib import Path #Path helps us work with file and folder paths.
import pandas as pd #is used to work with tabular data.
import numpy as np #is used for numerical operations.

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

# src/regression folder (one level above Baseline/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]     # src/regression
DATA_DIR = PROJECT_ROOT
RESULTS_DIR = PROJECT_ROOT / "results"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from preprocessing.preprocessing_Hla1 import create_preprocessor, prepare_features


# ============================================================
# 1. LOAD TRAINING DATA
# ============================================================

# X = Features (the information we give the model), so x contains booking inofrmation
# y = Target (the value we want the model to predict), so y contains ADR
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
groups_train = pd.read_csv(DATA_DIR / "groups_train.csv").iloc[:, 0]

# Reapply feature type preparation after reading the CSV
# (Agent IDs may be read as numbers).
X_train = prepare_features(X_train)

print("--- TRAINING DATA ---")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("Number of groups:", groups_train.nunique())


# ============================================================
# 2. CREATE PREPROCESSING PIPELINES
# ============================================================

# KNN uses distances -> numeric features are scaled.
preprocess_scaled = create_preprocessor(X_train, scale_numeric=True)

# XGBoost uses trees -> no scaling needed.
preprocess_unscaled = create_preprocessor(X_train, scale_numeric=False)


# ============================================================
# 3. DEFINE BASELINE REGRESSION MODELS (default settings)
# ============================================================

# Each entry: model name -> (preprocessor, model)
models = {
    "KNN": (
        preprocess_scaled,
        KNeighborsRegressor(n_jobs=-1)      # default: k = 5
    ),

    "XGBoost": (
        preprocess_unscaled,
        XGBRegressor(
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        )
    ),
}


# ============================================================
# 4. DEFINE CROSS-VALIDATION
# ============================================================

cv = GroupKFold(n_splits=5)

scoring = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "R2": "r2"
}


# ============================================================
# 5. TRAIN AND EVALUATE EACH MODEL
# ============================================================

results = []

for model_name, (preprocess, model) in models.items():

    print("\n" + "=" * 60, flush=True)
    print("Evaluating:", model_name, flush=True)
    print("=" * 60, flush=True)

    model_pipeline = Pipeline([
        ("preprocessing", preprocess),
        ("model", model)
    ])

    scores = cross_validate(
        model_pipeline,
        X_train,
        y_train,
        cv=cv,
        groups=groups_train,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    # Convert negative sklearn error scores into positive values.
    mae_scores = -scores["test_MAE"]
    mse_scores = -scores["test_MSE"]
    r2_scores = scores["test_R2"]
    fit_times = scores["fit_time"]

    # Calculate RMSE for each fold.
    rmse_scores = np.sqrt(mse_scores)

    print("\nIndividual fold results:")

    for i in range(5):
        print(
            f"Fold {i + 1}: "
            f"MAE={mae_scores[i]:.2f}, "
            f"RMSE={rmse_scores[i]:.2f}, "
            f"R2={r2_scores[i]:.4f}, "
            f"fit time={fit_times[i]:.1f}s",
            flush=True
        )

    results.append({
        "Model": model_name,

        "MAE Mean": mae_scores.mean(),
        "MAE Std": mae_scores.std(),

        "MSE Mean": mse_scores.mean(),
        "MSE Std": mse_scores.std(),

        "RMSE Mean": rmse_scores.mean(),
        "RMSE Std": rmse_scores.std(),

        "R2 Mean": r2_scores.mean(),
        "R2 Std": r2_scores.std(),

        "Fit Time Mean (s)": fit_times.mean()
    })

    print("\nAverage results:", flush=True)
    print("MAE:", round(mae_scores.mean(), 4), flush=True)
    print("MSE:", round(mse_scores.mean(), 4), flush=True)
    print("RMSE:", round(rmse_scores.mean(), 4), flush=True)
    print("R2:", round(r2_scores.mean(), 4), flush=True)


# ============================================================
# 6. DISPLAY MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

# Sort models by RMSE (lower is better).
results_df = results_df.sort_values(by="RMSE Mean", ascending=True)

print("\n\n")
print("=" * 90)
print("BASELINE REGRESSION MODEL COMPARISON (KNN / XGBoost)")
print("=" * 90)

print(results_df.round(4).to_string(index=False))


# ============================================================
# 7. SAVE RESULTS
# ============================================================

RESULTS_DIR.mkdir(exist_ok=True)

results_df.to_csv(
    RESULTS_DIR / "baseline_regression_hla_results.csv",
    index=False
)

print("\nResults saved to results/baseline_regression_hla_results.csv")
print("\nBaseline regression evaluation completed.")