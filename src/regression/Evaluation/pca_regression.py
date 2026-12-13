import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # save the figure to a file
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
if str(REGRESSION_ROOT) not in sys.path:
    sys.path.insert(0, str(REGRESSION_ROOT))
from preprocessing.preprocessing_Hla1 import create_preprocessor, prepare_features

RESULTS_DIR = REGRESSION_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD TRAINING DATA (the test set is NOT used here)
# ============================================================

X_train = pd.read_csv(REGRESSION_ROOT / "X_train.csv")
y_train = pd.read_csv(REGRESSION_ROOT / "y_train.csv").squeeze("columns")
groups_train = pd.read_csv(REGRESSION_ROOT / "groups_train.csv").iloc[:, 0]

X_train = prepare_features(X_train)

preprocess = create_preprocessor(X_train)

# PCA cannot take sparse data, so make the preprocessing output a normal
# (dense) array. This only affects the experiments in this file.
preprocess.set_params(sparse_threshold=0)


# ============================================================
# 2. HOW MUCH VARIANCE DOES EACH COMPONENT KEEP?
# ============================================================
# Fitted on the training data only, just to choose the number of components.
# (No target values are used by PCA, and no test data is touched.)

X_processed = preprocess.fit_transform(X_train)
pca_full = PCA(random_state=42).fit(X_processed)
cumulative = np.cumsum(pca_full.explained_variance_ratio_)

print("\n--- EXPLAINED VARIANCE ---")
print("Features after preprocessing:", X_processed.shape[1])
for target in [0.80, 0.90, 0.95, 0.99]:
    n = int(np.searchsorted(cumulative, target) + 1)
    print(f"{int(target * 100)}% of the variance needs {n} components")

plt.figure(figsize=(8, 4))
plt.plot(range(1, len(cumulative) + 1), cumulative)
plt.axhline(0.95, linestyle="--", color="gray")
plt.xlabel("Number of principal components")
plt.ylabel("Cumulative explained variance")
plt.title("PCA explained variance (training data)")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "pca_explained_variance.png", dpi=150)
print("Figure saved to results/figures/pca_explained_variance.png")


# ============================================================
# 3. COMPARE: ORIGINAL FEATURES vs PCA FEATURES
# ============================================================
# PCA is a step INSIDE the pipeline, so in every fold it is fitted
# on that fold's training part only.

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
}

# None = no PCA. A float keeps enough components for that share of variance.
pca_options = {
    "Original features": None,
    "PCA (90% variance)": 0.90,
    "PCA (95% variance)": 0.95,
    "PCA (99% variance)": 0.99,
}

cv = GroupKFold(n_splits=5)
scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2"
}

results = []

for model_name, model in models.items():
    for option_name, variance in pca_options.items():

        steps = [("preprocessing", preprocess)]
        if variance is not None:
            steps.append(("pca", PCA(n_components=variance, random_state=42)))
        steps.append(("model", model))

        scores = cross_validate(
            Pipeline(steps), X_train, y_train,
            cv=cv, groups=groups_train,
            scoring=scoring, n_jobs=1
        )

        row = {
            "Model": model_name,
            "Features": option_name,
            "MAE Mean": -scores["test_mae"].mean(),
            "RMSE Mean": -scores["test_rmse"].mean(),
            "RMSE Std": scores["test_rmse"].std(),
            "R2 Mean": scores["test_r2"].mean(),
            "Fit Time Mean (s)": scores["fit_time"].mean(),
        }
        results.append(row)

        print(f"{model_name:18s} {option_name:20s} "
              f"RMSE={row['RMSE Mean']:.2f}  R2={row['R2 Mean']:.3f}",
              flush=True)


# ============================================================
# 4. SAVE AND DISPLAY
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 90)
print("REGRESSION: ORIGINAL FEATURES vs PCA")
print("=" * 90)
print(results_df.round(4).to_string(index=False))

results_df.to_csv(RESULTS_DIR / "pca_regression_results.csv", index=False)
print("\nResults saved to results/pca_regression_results.csv")

# Figure: RMSE of each model with and without PCA
plt.figure(figsize=(9, 5))
pivot = results_df.pivot(index="Model", columns="Features", values="RMSE Mean")
pivot = pivot[list(pca_options.keys())]
pivot.plot(kind="bar", ax=plt.gca())
plt.ylabel("Cross-validated RMSE (lower is better)")
plt.title("Original Features vs PCA (Regression)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "pca_original_vs_pca_rmse.png", dpi=150)
print("Figure saved to results/figures/pca_original_vs_pca_rmse.png")