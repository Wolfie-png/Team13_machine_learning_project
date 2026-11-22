import sys
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import GroupKFold, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
if str(REGRESSION_ROOT) not in sys.path:
    sys.path.insert(0, str(REGRESSION_ROOT))
from preprocessing.preprocessing_fatema1 import create_preprocessor, prepare_features


# ============================================================
# 1. LOAD TRAINING DATA (the test set is NOT used here)
# ============================================================

X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv").squeeze("columns")
groups_train = pd.read_csv("groups_train.csv").iloc[:, 0]

X_train = prepare_features(X_train)

preprocess = create_preprocessor(X_train)


# ============================================================
# 2. MODELS AND SEARCH SPACES
# ============================================================
# Each entry: (model, hyperparameters to try, number of random combinations)
# Linear Regression has no hyperparameters, so its tuned version is Ridge
# (alpha controls how strongly large weights are penalized).

searches = {
    "Linear Regression (Ridge)": (
        Ridge(),
        {"model__alpha": [0.01, 0.1, 1, 10, 100, 1000]},
        None                      # None = try every value (grid search)
    ),

    "Decision Tree": (
        DecisionTreeRegressor(random_state=42),
        {
            "model__max_depth": [6, 8, 10, 15, 20],
            "model__min_samples_leaf": [1, 5, 10, 20],
            "model__min_samples_split": [2, 10, 20],
        },
        15
    ),

    "Random Forest": (
        RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        {
            "model__max_depth": [15, 25],
            "model__min_samples_leaf": [1, 3, 5],
            "model__max_features": [0.3, 0.5],
            "model__max_samples": [0.5, 0.8],
        },
        8
    ),
}


# ============================================================
# 3. SAME CROSS-VALIDATION AS THE BASELINE
# ============================================================

cv = GroupKFold(n_splits=5)

scoring = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2"
}


# ============================================================
# 4. TUNE EACH MODEL
# ============================================================

results = []

for model_name, (model, param_space, n_iter) in searches.items():

    print("\n" + "=" * 60, flush=True)
    print("Tuning:", model_name, flush=True)
    print("=" * 60, flush=True)

    model_pipeline = Pipeline([
        ("preprocessing", preprocess),
        ("model", model)
    ])

    if n_iter is None:
        search = GridSearchCV(
            model_pipeline, param_space,
            scoring=scoring, refit="rmse",
            cv=cv, n_jobs=1, verbose=1
        )
    else:
        search = RandomizedSearchCV(
            model_pipeline, param_space, n_iter=n_iter,
            scoring=scoring, refit="rmse",
            cv=cv, n_jobs=1, verbose=1, random_state=42
        )

    search.fit(X_train, y_train, groups=groups_train)

    # Results of the best combination found
    best = search.best_index_
    cv_results = search.cv_results_

    best_params = {
        name.replace("model__", ""): value
        for name, value in search.best_params_.items()
    }

    print("\nBest parameters:", best_params)
    print("RMSE:", round(-cv_results["mean_test_rmse"][best], 4))
    print("MAE :", round(-cv_results["mean_test_mae"][best], 4))
    print("R2  :", round(cv_results["mean_test_r2"][best], 4), flush=True)

    results.append({
        "Model": model_name,
        "Best Parameters": str(best_params),
        "MAE Mean": -cv_results["mean_test_mae"][best],
        "RMSE Mean": -cv_results["mean_test_rmse"][best],
        "RMSE Std": cv_results["std_test_rmse"][best],
        "R2 Mean": cv_results["mean_test_r2"][best],
    })

    # Save the best pipeline (already refit on the full training set)
    Path("artifacts").mkdir(exist_ok=True)
    safe_name = model_name.split(" (")[0].lower().replace(" ", "_")
    joblib.dump(search.best_estimator_, f"artifacts/regression_{safe_name}_tuned.joblib")


# ============================================================
# 5. SAVE AND DISPLAY
# ============================================================

results_df = pd.DataFrame(results).sort_values("RMSE Mean")

print("\n\n" + "=" * 90)
print("TUNED REGRESSION MODEL COMPARISON")
print("=" * 90)
print(results_df.drop(columns="Best Parameters").round(4).to_string(index=False))

results_df.to_csv("tuned_regression_results.csv", index=False)
print("\nResults saved to tuned_regression_results.csv")