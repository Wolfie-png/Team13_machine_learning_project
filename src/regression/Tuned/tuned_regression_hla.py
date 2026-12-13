import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import optuna

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT          # X_train.csv etc. are in the regression folder
RESULTS_DIR = PROJECT_ROOT / "results"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from preprocessing.preprocessing_Hla1 import create_preprocessor, prepare_features

RANDOM_STATE = 42
N_TRIALS = {"KNN": 30, "XGBoost": 40}     # number of Optuna trials per model

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# 1. LOAD TRAINING DATA ONLY (the test set is NOT loaded)
# ============================================================

X_train = pd.read_csv(DATA_DIR / "X_train.csv")
y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
groups_train = pd.read_csv(DATA_DIR / "groups_train.csv").iloc[:, 0]

X_train = prepare_features(X_train)

print("--- TRAINING DATA ---")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("Number of groups:", groups_train.nunique())


# ============================================================
# 2. PREPROCESSING (same choices as the baseline)
# ============================================================

preprocess_scaled = create_preprocessor(X_train, scale_numeric=True)      # KNN
preprocess_unscaled = create_preprocessor(X_train, scale_numeric=False)   # XGBoost


# ============================================================
# 3. SEARCH SPACES AND MODEL BUILDERS
# ============================================================

def suggest_knn(trial):
    return {
        "n_neighbors": trial.suggest_int("n_neighbors", 3, 50),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "p": trial.suggest_categorical("p", [1, 2]),
    }


def build_knn(params):
    return KNeighborsRegressor(n_jobs=-1, **params)


def suggest_xgb(trial):
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
    }


def build_xgb(params):
    return XGBRegressor(
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        **params
    )


# model name -> (preprocessor, suggest function, builder function)
MODELS = {
    "KNN": (preprocess_scaled, suggest_knn, build_knn),
    "XGBoost": (preprocess_unscaled, suggest_xgb, build_xgb),
}


# ============================================================
# 4. CROSS-VALIDATION (same as the baseline)
# ============================================================

cv = GroupKFold(n_splits=5)

scoring = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def cv_scores(pipeline):
    return cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        groups=groups_train,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )


# ============================================================
# 5. TUNE EACH MODEL WITH OPTUNA
# ============================================================

RESULTS_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

results = []

for model_name, (preprocess, suggest, build) in MODELS.items():

    print("\n" + "=" * 60, flush=True)
    print("Tuning:", model_name, f"({N_TRIALS[model_name]} trials)", flush=True)
    print("=" * 60, flush=True)

    # Optuna objective: mean 5-fold CV RMSE (lower is better)
    def objective(trial):
        params = suggest(trial)
        pipeline = Pipeline([
            ("preprocessing", preprocess),
            ("model", build(params)),
        ])
        scores = cv_scores(pipeline)
        return -scores["test_RMSE"].mean()

    def print_trial(study, trial):
        print(
            f"Trial {trial.number + 1:>3}: RMSE={trial.value:.4f} "
            f"(best so far {study.best_value:.4f})",
            flush=True,
        )

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    study.optimize(
        objective,
        n_trials=N_TRIALS[model_name],
        callbacks=[print_trial],
    )

    best_params = study.best_params
    print("\nBest parameters:", best_params, flush=True)

    # Full CV metrics of the best configuration
    best_pipeline = Pipeline([
        ("preprocessing", preprocess),
        ("model", build(best_params)),
    ])
    scores = cv_scores(best_pipeline)

    mae_scores = -scores["test_MAE"]
    mse_scores = -scores["test_MSE"]
    rmse_scores = -scores["test_RMSE"]
    r2_scores = scores["test_R2"]
    fit_times = scores["fit_time"]

    print("\nIndividual fold results (best configuration):")
    for i in range(5):
        print(
            f"Fold {i + 1}: "
            f"MAE={mae_scores[i]:.2f}, "
            f"RMSE={rmse_scores[i]:.2f}, "
            f"R2={r2_scores[i]:.4f}, "
            f"fit time={fit_times[i]:.1f}s",
            flush=True,
        )

    print("\nAverage results:")
    print("MAE:", round(mae_scores.mean(), 4))
    print("MSE:", round(mse_scores.mean(), 4))
    print("RMSE:", round(rmse_scores.mean(), 4))
    print("R2:", round(r2_scores.mean(), 4), flush=True)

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

        "Fit Time Mean (s)": fit_times.mean(),
        "Trials": N_TRIALS[model_name],
        "Best Params": json.dumps(best_params),
    })

    # Save every trial, for the report (search history)
    safe_name = model_name.lower()
    study.trials_dataframe().to_csv(
        RESULTS_DIR / f"optuna_trials_{safe_name}.csv", index=False
    )

    # Refit the best pipeline on ALL training rows and save it
    best_pipeline.fit(X_train, y_train)
    artifact_path = ARTIFACTS_DIR / f"regression_{safe_name}_tuned.joblib"
    joblib.dump(best_pipeline, artifact_path)
    print("Saved model:", artifact_path, flush=True)


# ============================================================
# 6. DISPLAY AND SAVE TUNED RESULTS
# ============================================================

results_df = pd.DataFrame(results).sort_values(by="RMSE Mean", ascending=True)

print("\n\n")
print("=" * 90)
print("TUNED REGRESSION MODEL COMPARISON (KNN / XGBoost)")
print("=" * 90)

print(results_df.drop(columns=["Best Params"]).round(4).to_string(index=False))

results_df.to_csv(RESULTS_DIR / "tuned_regression_hla_results.csv", index=False)
print("\nResults saved to results/tuned_regression_hla_results.csv")


# ============================================================
# 7. BASELINE VS TUNED COMPARISON
# ============================================================

baseline_path = RESULTS_DIR / "baseline_regression_hla_results.csv"

if baseline_path.exists():
    baseline_df = pd.read_csv(baseline_path)

    rows = []
    for name in results_df["Model"]:
        b = baseline_df[baseline_df["Model"] == name].iloc[0]
        t = results_df[results_df["Model"] == name].iloc[0]
        rows.append({
            "Model": name,
            "Baseline MAE": b["MAE Mean"],
            "Tuned MAE": t["MAE Mean"],
            "Baseline RMSE": b["RMSE Mean"],
            "Tuned RMSE": t["RMSE Mean"],
            "Baseline R2": b["R2 Mean"],
            "Tuned R2": t["R2 Mean"],
        })

    comparison_df = pd.DataFrame(rows)

    print("\n")
    print("=" * 90)
    print("BASELINE VS TUNED")
    print("=" * 90)
    print(comparison_df.round(4).to_string(index=False))

    comparison_df.to_csv(
        RESULTS_DIR / "baseline_vs_tuned_regression_hla.csv", index=False
    )
else:
    print("\nBaseline results file not found. Run the baseline script first.")

print("\nTuned regression evaluation completed.")

# import sys
# import json
# from pathlib import Path
# import pandas as pd
# import numpy as np
# import joblib
# import optuna

# from sklearn.model_selection import GroupKFold, cross_validate
# from sklearn.pipeline import Pipeline

# from sklearn.neighbors import KNeighborsRegressor
# from xgboost import XGBRegressor

# # Project folders
# PROJECT_ROOT = Path(__file__).resolve().parents[1]
# DATA_DIR = PROJECT_ROOT / "data"
# RESULTS_DIR = PROJECT_ROOT / "results"
# ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# if str(PROJECT_ROOT) not in sys.path:
#     sys.path.insert(0, str(PROJECT_ROOT))
# from preprocessing_Hla1 import create_preprocessor, prepare_features

# RANDOM_STATE = 42
# N_TRIALS = {"KNN": 30, "XGBoost": 40}     # number of Optuna trials per model

# optuna.logging.set_verbosity(optuna.logging.WARNING)


# # ============================================================
# # 1. LOAD TRAINING DATA ONLY (the test set is NOT loaded)
# # ============================================================

# X_train = pd.read_csv(DATA_DIR / "X_train.csv")
# y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
# groups_train = pd.read_csv(DATA_DIR / "groups_train.csv").iloc[:, 0]

# X_train = prepare_features(X_train)

# print("--- TRAINING DATA ---")
# print("X_train shape:", X_train.shape)
# print("y_train shape:", y_train.shape)
# print("Number of groups:", groups_train.nunique())


# # ============================================================
# # 2. PREPROCESSING (same choices as the baseline)
# # ============================================================

# preprocess_scaled = create_preprocessor(X_train, scale_numeric=True)      # KNN
# preprocess_unscaled = create_preprocessor(X_train, scale_numeric=False)   # XGBoost


# # ============================================================
# # 3. SEARCH SPACES AND MODEL BUILDERS
# # ============================================================

# def suggest_knn(trial):
#     return {
#         "n_neighbors": trial.suggest_int("n_neighbors", 3, 50),
#         "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
#         "p": trial.suggest_categorical("p", [1, 2]),
#     }


# def build_knn(params):
#     return KNeighborsRegressor(n_jobs=-1, **params)


# def suggest_xgb(trial):
#     return {
#         "n_estimators": trial.suggest_int("n_estimators", 100, 600),
#         "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
#         "max_depth": trial.suggest_int("max_depth", 3, 12),
#         "subsample": trial.suggest_float("subsample", 0.5, 1.0),
#         "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
#         "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
#         "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
#     }


# def build_xgb(params):
#     return XGBRegressor(
#         tree_method="hist",
#         random_state=RANDOM_STATE,
#         n_jobs=-1,
#         **params
#     )


# # model name -> (preprocessor, suggest function, builder function)
# MODELS = {
#     "KNN": (preprocess_scaled, suggest_knn, build_knn),
#     "XGBoost": (preprocess_unscaled, suggest_xgb, build_xgb),
# }


# # ============================================================
# # 4. CROSS-VALIDATION (same as the baseline)
# # ============================================================

# cv = GroupKFold(n_splits=5)

# scoring = {
#     "MAE": "neg_mean_absolute_error",
#     "MSE": "neg_mean_squared_error",
#     "RMSE": "neg_root_mean_squared_error",
#     "R2": "r2",
# }


# def cv_scores(pipeline):
#     return cross_validate(
#         pipeline,
#         X_train,
#         y_train,
#         cv=cv,
#         groups=groups_train,
#         scoring=scoring,
#         n_jobs=1,
#         return_train_score=False,
#     )


# # ============================================================
# # 5. TUNE EACH MODEL WITH OPTUNA
# # ============================================================

# RESULTS_DIR.mkdir(exist_ok=True)
# ARTIFACTS_DIR.mkdir(exist_ok=True)

# results = []

# for model_name, (preprocess, suggest, build) in MODELS.items():

#     print("\n" + "=" * 60, flush=True)
#     print("Tuning:", model_name, f"({N_TRIALS[model_name]} trials)", flush=True)
#     print("=" * 60, flush=True)

#     # Optuna objective: mean 5-fold CV RMSE (lower is better)
#     def objective(trial):
#         params = suggest(trial)
#         pipeline = Pipeline([
#             ("preprocessing", preprocess),
#             ("model", build(params)),
#         ])
#         scores = cv_scores(pipeline)
#         return -scores["test_RMSE"].mean()

#     def print_trial(study, trial):
#         print(
#             f"Trial {trial.number + 1:>3}: RMSE={trial.value:.4f} "
#             f"(best so far {study.best_value:.4f})",
#             flush=True,
#         )

#     study = optuna.create_study(
#         direction="minimize",
#         sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
#     )
#     study.optimize(
#         objective,
#         n_trials=N_TRIALS[model_name],
#         callbacks=[print_trial],
#     )

#     best_params = study.best_params
#     print("\nBest parameters:", best_params, flush=True)

#     # Full CV metrics of the best configuration
#     best_pipeline = Pipeline([
#         ("preprocessing", preprocess),
#         ("model", build(best_params)),
#     ])
#     scores = cv_scores(best_pipeline)

#     mae_scores = -scores["test_MAE"]
#     mse_scores = -scores["test_MSE"]
#     rmse_scores = -scores["test_RMSE"]
#     r2_scores = scores["test_R2"]
#     fit_times = scores["fit_time"]

#     print("\nIndividual fold results (best configuration):")
#     for i in range(5):
#         print(
#             f"Fold {i + 1}: "
#             f"MAE={mae_scores[i]:.2f}, "
#             f"RMSE={rmse_scores[i]:.2f}, "
#             f"R2={r2_scores[i]:.4f}, "
#             f"fit time={fit_times[i]:.1f}s",
#             flush=True,
#         )

#     print("\nAverage results:")
#     print("MAE:", round(mae_scores.mean(), 4))
#     print("MSE:", round(mse_scores.mean(), 4))
#     print("RMSE:", round(rmse_scores.mean(), 4))
#     print("R2:", round(r2_scores.mean(), 4), flush=True)

#     results.append({
#         "Model": model_name,

#         "MAE Mean": mae_scores.mean(),
#         "MAE Std": mae_scores.std(),

#         "MSE Mean": mse_scores.mean(),
#         "MSE Std": mse_scores.std(),

#         "RMSE Mean": rmse_scores.mean(),
#         "RMSE Std": rmse_scores.std(),

#         "R2 Mean": r2_scores.mean(),
#         "R2 Std": r2_scores.std(),

#         "Fit Time Mean (s)": fit_times.mean(),
#         "Trials": N_TRIALS[model_name],
#         "Best Params": json.dumps(best_params),
#     })

#     # Save every trial, for the report (search history)
#     safe_name = model_name.lower()
#     study.trials_dataframe().to_csv(
#         RESULTS_DIR / f"optuna_trials_{safe_name}.csv", index=False
#     )

#     # Refit the best pipeline on ALL training rows and save it
#     best_pipeline.fit(X_train, y_train)
#     artifact_path = ARTIFACTS_DIR / f"regression_{safe_name}_tuned.joblib"
#     joblib.dump(best_pipeline, artifact_path)
#     print("Saved model:", artifact_path, flush=True)


# # ============================================================
# # 6. DISPLAY AND SAVE TUNED RESULTS
# # ============================================================

# results_df = pd.DataFrame(results).sort_values(by="RMSE Mean", ascending=True)

# print("\n\n")
# print("=" * 90)
# print("TUNED REGRESSION MODEL COMPARISON (KNN / XGBoost)")
# print("=" * 90)

# print(results_df.drop(columns=["Best Params"]).round(4).to_string(index=False))

# results_df.to_csv(RESULTS_DIR / "tuned_regression_hla_results.csv", index=False)
# print("\nResults saved to results/tuned_regression_hla_results.csv")


# # ============================================================
# # 7. BASELINE VS TUNED COMPARISON
# # ============================================================

# baseline_path = RESULTS_DIR / "baseline_regression_hla_results.csv"

# if baseline_path.exists():
#     baseline_df = pd.read_csv(baseline_path)

#     rows = []
#     for name in results_df["Model"]:
#         b = baseline_df[baseline_df["Model"] == name].iloc[0]
#         t = results_df[results_df["Model"] == name].iloc[0]
#         rows.append({
#             "Model": name,
#             "Baseline MAE": b["MAE Mean"],
#             "Tuned MAE": t["MAE Mean"],
#             "Baseline RMSE": b["RMSE Mean"],
#             "Tuned RMSE": t["RMSE Mean"],
#             "Baseline R2": b["R2 Mean"],
#             "Tuned R2": t["R2 Mean"],
#         })

#     comparison_df = pd.DataFrame(rows)

#     print("\n")
#     print("=" * 90)
#     print("BASELINE VS TUNED")
#     print("=" * 90)
#     print(comparison_df.round(4).to_string(index=False))

#     comparison_df.to_csv(
#         RESULTS_DIR / "baseline_vs_tuned_regression_hla.csv", index=False
#     )
# else:
#     print("\nBaseline results file not found. Run the baseline script first.")

# print("\nTuned regression evaluation completed.")