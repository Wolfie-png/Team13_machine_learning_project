# import sys
# from pathlib import Path
# import pandas as pd
# import numpy as np

# from sklearn.model_selection import GroupKFold, cross_validate
# from sklearn.pipeline import Pipeline

# from sklearn.linear_model import LinearRegression
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.ensemble import RandomForestRegressor

# REGRESSION_ROOT = Path(__file__).resolve().parents[1]
# if str(REGRESSION_ROOT) not in sys.path:
#     sys.path.insert(0, str(REGRESSION_ROOT))
# # Import the functions from the sibling preprocessing package.
# from preprocessing.preprocessing_fatema1 import create_preprocessor, prepare_features


# # ============================================================
# # 1. LOAD TRAINING DATA
# # ============================================================

# X_train = pd.read_csv("X_train.csv")
# y_train = pd.read_csv("y_train.csv").squeeze("columns")
# groups_train = pd.read_csv("groups_train.csv").iloc[:, 0]

# # Reapply feature type preparation after reading CSV.
# # CSV may cause Agent IDs to be inferred as numbers.
# # This also keeps feature preparation consistent.
# X_train = prepare_features(X_train)

# print("--- TRAINING DATA ---")
# print("X_train shape:", X_train.shape)
# print("y_train shape:", y_train.shape)
# print("Number of groups:", groups_train.nunique())


# # ============================================================
# # 2. CREATE PREPROCESSING PIPELINE
# # ============================================================

# # Reuse the preprocessing function defined in preprocessing.py.
# # No preprocessing logic is duplicated here.

# preprocess = create_preprocessor(X_train)


# # ============================================================
# # 3. DEFINE BASELINE REGRESSION MODELS
# # ============================================================

# models = {
#     "Linear Regression": LinearRegression(),

#     "Decision Tree": DecisionTreeRegressor(
#         random_state=42
#     ),

#     "Random Forest": RandomForestRegressor(
#         n_estimators=100,
#         random_state=42,
#         n_jobs=-1
#     )
# }


# # ============================================================
# # 4. DEFINE CROSS-VALIDATION
# # ============================================================

# cv = GroupKFold(n_splits=5)

# scoring = {
#     "MAE": "neg_mean_absolute_error",
#     "MSE": "neg_mean_squared_error",
#     "R2": "r2"
# }


# # ============================================================
# # 5. TRAIN AND EVALUATE EACH MODEL
# # ============================================================


# # ============================================================
# # 5. TRAIN AND EVALUATE EACH MODEL
# # ============================================================

# results = []

# for model_name, model in models.items():

#     print("\n" + "=" * 60, flush=True)
#     print("Evaluating:", model_name, flush=True)
#     print("=" * 60, flush=True)

#     model_pipeline = Pipeline([
#         ("preprocessing", preprocess),
#         ("model", model)
#     ])

#     scores = cross_validate(
#         model_pipeline,
#         X_train,
#         y_train,
#         cv=cv,
#         groups=groups_train,
#         scoring=scoring,
#         n_jobs=1,
#         return_train_score=False
#     )

#     # Convert negative sklearn error scores into positive values.
#     mae_scores = -scores["test_MAE"]
#     mse_scores = -scores["test_MSE"]
#     r2_scores = scores["test_R2"]

#     # Calculate RMSE for each fold.
#     rmse_scores = np.sqrt(mse_scores)

#     # Display individual fold results.
#     print("\nIndividual fold results:")

#     for i in range(5):
#         print(
#             f"Fold {i + 1}: "
#             f"MAE={mae_scores[i]:.2f}, "
#             f"RMSE={rmse_scores[i]:.2f}, "
#             f"R2={r2_scores[i]:.4f}",
#             flush=True
#         )

#     # Store average and standard deviation.
#     results.append({
#         "Model": model_name,

#         "MAE Mean": mae_scores.mean(),
#         "MAE Std": mae_scores.std(),

#         "MSE Mean": mse_scores.mean(),
#         "MSE Std": mse_scores.std(),

#         "RMSE Mean": rmse_scores.mean(),
#         "RMSE Std": rmse_scores.std(),

#         "R2 Mean": r2_scores.mean(),
#         "R2 Std": r2_scores.std()
#     })

#     print("\nAverage results:", flush=True)
#     print("MAE:", round(mae_scores.mean(), 4), flush=True)
#     print("MSE:", round(mse_scores.mean(), 4), flush=True)
#     print("RMSE:", round(rmse_scores.mean(), 4), flush=True)
#     print("R2:", round(r2_scores.mean(), 4), flush=True)

# # ============================================================
# # 6. DISPLAY MODEL COMPARISON
# # ============================================================

# results_df = pd.DataFrame(results)

# # Sort models by RMSE (lower is better).

# results_df = results_df.sort_values(
#     by="RMSE Mean",
#     ascending=True
# )

# print("\n\n")
# print("=" * 90)
# print("BASELINE REGRESSION MODEL COMPARISON")
# print("=" * 90)

# print(results_df.round(4).to_string(index=False))


# # ============================================================
# # 7. SAVE RESULTS
# # ============================================================

# results_df.to_csv(
#     "baseline_regression_results.csv",
#     index=False
# )

# print("\nResults saved to baseline_regression_results.csv")
# print("\nBaseline regression evaluation completed.")
import sys
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
if str(REGRESSION_ROOT) not in sys.path:
    sys.path.insert(0, str(REGRESSION_ROOT))
# Import the functions from the sibling preprocessing package.
from preprocessing.preprocessing_Hla1 import create_preprocessor, prepare_features

RESULTS_DIR = REGRESSION_ROOT / "results"


# ============================================================
# 1. LOAD TRAINING DATA
# ============================================================

X_train = pd.read_csv(REGRESSION_ROOT / "X_train.csv")
y_train = pd.read_csv(REGRESSION_ROOT / "y_train.csv").squeeze("columns")
groups_train = pd.read_csv(REGRESSION_ROOT / "groups_train.csv").iloc[:, 0]

# Reapply feature type preparation after reading CSV.
# CSV may cause Agent IDs to be inferred as numbers.
# This also keeps feature preparation consistent.
X_train = prepare_features(X_train)

print("--- TRAINING DATA ---")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("Number of groups:", groups_train.nunique())


# ============================================================
# 2. CREATE PREPROCESSING PIPELINE
# ============================================================

# Reuse the preprocessing function defined in preprocessing.py.
# No preprocessing logic is duplicated here.

preprocess = create_preprocessor(X_train)


# ============================================================
# 3. DEFINE BASELINE REGRESSION MODELS
# ============================================================

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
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

for model_name, model in models.items():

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

    # Training time of each fold (seconds).
    fit_times = scores["fit_time"]

    # Calculate RMSE for each fold.
    rmse_scores = np.sqrt(mse_scores)

    # Display individual fold results.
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

    # Store average and standard deviation.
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
    print("Fit time per fold (s):", round(fit_times.mean(), 1), flush=True)

# ============================================================
# 6. DISPLAY MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

# Sort models by RMSE (lower is better).

results_df = results_df.sort_values(
    by="RMSE Mean",
    ascending=True
)

print("\n\n")
print("=" * 90)
print("BASELINE REGRESSION MODEL COMPARISON")
print("=" * 90)

print(results_df.round(4).to_string(index=False))


# ============================================================
# 7. SAVE RESULTS
# ============================================================

RESULTS_DIR.mkdir(exist_ok=True)

results_df.to_csv(
    RESULTS_DIR / "baseline_regression_results_fatema.csv",
    index=False
)

print("\nResults saved to results/baseline_regression_results_fatema.csv")
print("\nBaseline regression evaluation completed.")