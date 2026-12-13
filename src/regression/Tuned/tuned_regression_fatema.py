# import sys
# from pathlib import Path
# import pandas as pd
# import joblib

# from sklearn.model_selection import GroupKFold, GridSearchCV, RandomizedSearchCV
# from sklearn.pipeline import Pipeline

# from sklearn.linear_model import Ridge
# from sklearn.tree import DecisionTreeRegressor
# from sklearn.ensemble import RandomForestRegressor

# REGRESSION_ROOT = Path(__file__).resolve().parents[1]
# if str(REGRESSION_ROOT) not in sys.path:
#     sys.path.insert(0, str(REGRESSION_ROOT))
# from preprocessing.preprocessing_fatema1 import create_preprocessor, prepare_features


# # ============================================================
# # 1. LOAD TRAINING DATA (the test set is NOT used here)
# # ============================================================

# X_train = pd.read_csv("X_train.csv")
# y_train = pd.read_csv("y_train.csv").squeeze("columns")
# groups_train = pd.read_csv("groups_train.csv").iloc[:, 0]

# X_train = prepare_features(X_train)

# preprocess = create_preprocessor(X_train)


# # ============================================================
# # 2. MODELS AND SEARCH SPACES
# # ============================================================
# # Each entry: (model, hyperparameters to try, number of random combinations)
# # Linear Regression has no hyperparameters, so its tuned version is Ridge
# # (alpha controls how strongly large weights are penalized).

# searches = {
#     "Linear Regression (Ridge)": (
#         Ridge(),
#         {"model__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
#         None                      # None = try every value (grid search)
#     ),

#     "Decision Tree": (
#         DecisionTreeRegressor(random_state=42),
#         {
#             "model__max_depth": [6, 8, 10, 15, 20],
#             "model__min_samples_leaf": [1, 5, 10, 20],
#             "model__min_samples_split": [2, 10, 20],
#         },
#         15
#     ),

#     "Random Forest": (
#         RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
#         {
#             "model__max_depth": [15, 25],
#             "model__min_samples_leaf": [1, 3, 5],
#             "model__max_features": [0.3, 0.5],
#             "model__max_samples": [0.5, 0.8],
#         },
#         8
#     ),
# }


# # ============================================================
# # 3. SAME CROSS-VALIDATION AS THE BASELINE
# # ============================================================

# cv = GroupKFold(n_splits=5)

# scoring = {
#     "rmse": "neg_root_mean_squared_error",
#     "mae": "neg_mean_absolute_error",
#     "r2": "r2"
# }


# # ============================================================
# # 4. TUNE EACH MODEL
# # ============================================================

# results = []

# for model_name, (model, param_space, n_iter) in searches.items():

#     print("\n" + "=" * 60, flush=True)
#     print("Tuning:", model_name, flush=True)
#     print("=" * 60, flush=True)

#     model_pipeline = Pipeline([
#         ("preprocessing", preprocess),
#         ("model", model)
#     ])

#     if n_iter is None:
#         search = GridSearchCV(
#             model_pipeline, param_space,
#             scoring=scoring, refit="rmse",
#             cv=cv, n_jobs=1, verbose=1
#         )
#     else:
#         search = RandomizedSearchCV(
#             model_pipeline, param_space, n_iter=n_iter,
#             scoring=scoring, refit="rmse",
#             cv=cv, n_jobs=1, verbose=1, random_state=42
#         )

#     search.fit(X_train, y_train, groups=groups_train)

#     # Results of the best combination found
#     best = search.best_index_
#     cv_results = search.cv_results_

#     best_params = {
#         name.replace("model__", ""): value
#         for name, value in search.best_params_.items()
#     }

#     print("\nBest parameters:", best_params)
#     print("RMSE:", round(-cv_results["mean_test_rmse"][best], 4))
#     print("MAE :", round(-cv_results["mean_test_mae"][best], 4))
#     print("R2  :", round(cv_results["mean_test_r2"][best], 4), flush=True)

#     results.append({
#         "Model": model_name,
#         "Best Parameters": str(best_params),
#         "MAE Mean": -cv_results["mean_test_mae"][best],
#         "RMSE Mean": -cv_results["mean_test_rmse"][best],
#         "RMSE Std": cv_results["std_test_rmse"][best],
#         "R2 Mean": cv_results["mean_test_r2"][best],
#     })

#     # Save the best pipeline (already refit on the full training set)
#     Path("artifacts").mkdir(exist_ok=True)
#     safe_name = model_name.split(" (")[0].lower().replace(" ", "_")
#     joblib.dump(search.best_estimator_, f"artifacts/regression_{safe_name}_tuned.joblib")


# # ============================================================
# # 5. SAVE AND DISPLAY
# # ============================================================

# results_df = pd.DataFrame(results).sort_values("RMSE Mean")

# print("\n\n" + "=" * 90)
# print("TUNED REGRESSION MODEL COMPARISON")
# print("=" * 90)
# print(results_df.drop(columns="Best Parameters").round(4).to_string(index=False))

# results_df.to_csv("tuned_regression_results.csv", index=False)
# print("\nResults saved to tuned_regression_results.csv")
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import optuna

from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
if str(REGRESSION_ROOT) not in sys.path:
    sys.path.insert(0, str(REGRESSION_ROOT))
from preprocessing.preprocessing_Hla1 import create_preprocessor, prepare_features

RESULTS_DIR = REGRESSION_ROOT / "results"
ARTIFACTS_DIR = REGRESSION_ROOT / "artifacts"

RANDOM_STATE = 42

# How many Optuna trials (= hyperparameter combinations) to try per model.
N_TRIALS = {
    "Linear Regression (Ridge)": 15,
    "Decision Tree": 30,
    "Random Forest": 20,
}

# Stop a search early after this many seconds (None = no limit).
# Random Forest is slow, so the whole search is capped at 2 hours.
# (Optuna checks this only BETWEEN trials; it cannot stop a trial that is
# already running.)
TIMEOUT_SECONDS = {
    "Linear Regression (Ridge)": None,
    "Decision Tree": None,
    "Random Forest": 2 * 60 * 60,
}

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# 1. LOAD TRAINING DATA (the test set is NOT used here)
# ============================================================

X_train = pd.read_csv(REGRESSION_ROOT / "X_train.csv")
y_train = pd.read_csv(REGRESSION_ROOT / "y_train.csv").squeeze("columns")
groups_train = pd.read_csv(REGRESSION_ROOT / "groups_train.csv").iloc[:, 0]

X_train = prepare_features(X_train)

print("--- TRAINING DATA ---")
print("X_train shape:", X_train.shape)
print("Number of groups:", groups_train.nunique())

preprocess = create_preprocessor(X_train)


# ============================================================
# 2. SEARCH SPACES (what Optuna is allowed to try)
# ============================================================
# Each suggest function describes the range of every hyperparameter.
# Each build function creates the model from the chosen values.
#
# Linear Regression has no hyperparameters, so its tuned version is Ridge
# (alpha controls how strongly large weights are penalized).

def suggest_ridge(trial):
    return {
        "alpha": trial.suggest_float("alpha", 0.001, 1000, log=True),
    }

def build_ridge(params):
    return Ridge(**params)


def suggest_tree(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 6, 40),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 40),
    }

def build_tree(params):
    return DecisionTreeRegressor(random_state=RANDOM_STATE, **params)


def suggest_forest(trial):
    return {
        "n_estimators": 100,
        "max_depth": trial.suggest_int("max_depth", 15, 40),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        "max_features": trial.suggest_float("max_features", 0.3, 0.7),
        "max_samples": trial.suggest_float("max_samples", 0.4, 0.8),
    }

def build_forest(params):
    return RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)


# model name -> (suggest function, build function)
MODELS = {
    "Linear Regression (Ridge)": (suggest_ridge, build_ridge),
    "Decision Tree": (suggest_tree, build_tree),
    "Random Forest": (suggest_forest, build_forest),
}


# ============================================================
# 3. SAME CROSS-VALIDATION AS THE BASELINE
# ============================================================

cv = GroupKFold(n_splits=5)

scoring = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}


# ============================================================
# 4. TUNE EACH MODEL WITH OPTUNA
# ============================================================

RESULTS_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Finished trials are saved in this file. If the script is stopped (or the
# computer sleeps), run it again and it continues where it stopped.
# Delete this file if you change a search space above.
STORAGE = f"sqlite:///{RESULTS_DIR / 'optuna_fatema.db'}"

results = []

for model_name, (suggest, build) in MODELS.items():

    print("\n" + "=" * 60, flush=True)
    print("Tuning:", model_name, f"({N_TRIALS[model_name]} trials)", flush=True)
    print("=" * 60, flush=True)

    safe_name = model_name.split(" (")[0].lower().replace(" ", "_")

    # The objective is what Optuna tries to minimize:
    # the average validation RMSE over the 5 grouped folds.
    # If a trial is clearly worse than earlier trials after a few folds,
    # Optuna stops it early ("pruning") to save time.
    def objective(trial):
        params = suggest(trial)
        fold_rmse = []

        for fold, (train_idx, val_idx) in enumerate(
                cv.split(X_train, y_train, groups_train)):

            pipeline = Pipeline([
                ("preprocessing", clone(preprocess)),
                ("model", build(params))
            ])
            pipeline.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])

            predictions = pipeline.predict(X_train.iloc[val_idx])
            rmse = np.sqrt(mean_squared_error(y_train.iloc[val_idx], predictions))
            fold_rmse.append(rmse)

            trial.report(np.mean(fold_rmse), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return np.mean(fold_rmse)

    def print_trial(study, trial):
        if trial.value is None:
            print(f"Trial {trial.number + 1:>3}: stopped early (not promising)",
                  flush=True)
        else:
            minutes = trial.duration.total_seconds() / 60
            print(f"Trial {trial.number + 1:>3}: RMSE={trial.value:.4f} "
                  f"(best so far {study.best_value:.4f}), "
                  f"took {minutes:.1f} min", flush=True)

    study = optuna.create_study(
        study_name=f"fatema_{safe_name}",
        storage=STORAGE,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    )

    # Trials already saved from an earlier run count towards the total.
    remaining = max(N_TRIALS[model_name] - len(study.trials), 0)
    print(f"Trials already finished: {len(study.trials)}, "
          f"to run now: {remaining}", flush=True)

    start = time.time()
    study.optimize(
        objective,
        n_trials=remaining,
        timeout=TIMEOUT_SECONDS[model_name],
        callbacks=[print_trial]
    )
    # Total search time = sum of all trial durations (also correct when the
    # search was resumed from an earlier run).
    search_minutes = sum(t.duration.total_seconds() for t in study.trials
                         if t.duration is not None) / 60

    best_params = study.best_params
    print("\nBest parameters:", best_params, flush=True)

    # Full cross-validation metrics of the best configuration
    best_pipeline = Pipeline([
        ("preprocessing", preprocess),
        ("model", build(best_params))
    ])

    scores = cross_validate(
        best_pipeline,
        X_train,
        y_train,
        cv=cv,
        groups=groups_train,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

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
            flush=True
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
        "Trials": len(study.trials),
        "Search Time (min)": round(search_minutes, 1),
        "Best Params": json.dumps(best_params)
    })

    # Save every trial (the search history), useful for the report.
    study.trials_dataframe().to_csv(
        RESULTS_DIR / f"optuna_trials_{safe_name}.csv", index=False
    )

    # Refit the best pipeline on ALL training rows and save it.
    best_pipeline.fit(X_train, y_train)
    artifact_path = ARTIFACTS_DIR / f"regression_{safe_name}_tuned.joblib"
    joblib.dump(best_pipeline, artifact_path)
    print("Saved model:", artifact_path, flush=True)


# ============================================================
# 5. SAVE AND DISPLAY
# ============================================================

results_df = pd.DataFrame(results).sort_values(by="RMSE Mean", ascending=True)

print("\n\n" + "=" * 90)
print("TUNED REGRESSION MODEL COMPARISON (Ridge / Decision Tree / Random Forest)")
print("=" * 90)
print(results_df.drop(columns=["Best Params"]).round(4).to_string(index=False))

results_df.to_csv(RESULTS_DIR / "tuned_regression_results_fatema.csv", index=False)
print("\nResults saved to results/tuned_regression_results_fatema.csv")