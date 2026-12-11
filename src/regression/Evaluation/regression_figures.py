"""
Figures for the regression results (for the report and the demo).

Run AFTER final_evaluation_regression.py:
    py Evaluation/final_evaluation_regression.py
    py Evaluation/regression_figures.py

All figures are saved in results/figures/.
Figures 1-3 use cross-validation and test results from the CSV files.
Figures 4-7 show how the deployed model behaves on the test set. They are for
the report only: do not change any model because of them.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")                    # save figures to files
import matplotlib.pyplot as plt
import seaborn as sns

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
if str(REGRESSION_ROOT) not in sys.path:
    sys.path.insert(0, str(REGRESSION_ROOT))
from preprocessing.preprocessing_Hla1 import prepare_features

RESULTS_DIR = REGRESSION_ROOT / "results"
ARTIFACTS_DIR = REGRESSION_ROOT / "artifacts"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def save_figure(name):
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{name}.png", dpi=150)
    plt.close()
    print("Figure saved: results/figures/" + name + ".png")


def read_all(file_names):
    tables = [pd.read_csv(RESULTS_DIR / f) for f in file_names
              if (RESULTS_DIR / f).exists()]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def family(name):
    # "Linear Regression (Ridge)" and "Linear Regression" are the same family.
    return name.split(" (")[0]


# ============================================================
# 1. BASELINE vs TUNED (cross-validation, all models)
# ============================================================

baseline = read_all(["baseline_regression_results_fatema.csv",
                     "baseline_regression_hla_results.csv"])
tuned = read_all(["tuned_regression_results_fatema.csv",
                  "tuned_regression_hla_results.csv"])

baseline["Config"] = "Baseline"
tuned["Config"] = "Tuned"
both = pd.concat([baseline, tuned], ignore_index=True)
both["Family"] = both["Model"].map(family)

both.to_csv(RESULTS_DIR / "baseline_vs_tuned_regression_all.csv", index=False)
print("Saved: results/baseline_vs_tuned_regression_all.csv")

order = (both[both["Config"] == "Tuned"]
         .sort_values("RMSE Mean")["Family"].tolist())

fig, ax = plt.subplots(figsize=(9, 5))
width = 0.38
for offset, config, color in [(-width / 2, "Baseline", "#9aa5b1"),
                              (width / 2, "Tuned", "#2a7de1")]:
    part = both[both["Config"] == config].set_index("Family").loc[order]
    ax.bar(np.arange(len(order)) + offset, part["RMSE Mean"], width,
           yerr=part["RMSE Std"], capsize=3, label=config, color=color)
ax.set_xticks(np.arange(len(order)))
ax.set_xticklabels(order)
ax.set_ylabel("Cross-validated RMSE (lower is better)")
ax.set_title("Baseline vs Tuned Models (5-fold grouped CV)")
ax.legend()
save_figure("fig1_baseline_vs_tuned_rmse")


# ============================================================
# 2. HEATMAP OF CROSS-VALIDATION METRICS (all models)
# ============================================================

metrics = ["MAE Mean", "RMSE Mean", "R2 Mean"]
table = both.copy()
table["Row"] = table["Family"] + " (" + table["Config"].str.lower() + ")"
table = table.set_index("Row")[metrics].sort_values("RMSE Mean")

# Colour by quality: green = best in the column, red = worst.
quality = table.copy()
for column in metrics:
    low, high = table[column].min(), table[column].max()
    scaled = (table[column] - low) / (high - low + 1e-12)
    quality[column] = scaled if column == "R2 Mean" else 1 - scaled

plt.figure(figsize=(7, 0.55 * len(table) + 2))
sns.heatmap(quality, annot=table.round(3), fmt="", cmap="RdYlGn",
            cbar=False, linewidths=0.5,
            xticklabels=["MAE", "RMSE", "R²"])
plt.title("Cross-Validation Metrics (green = better)")
plt.ylabel("")
save_figure("fig2_metrics_heatmap")


# ============================================================
# 3. CROSS-VALIDATION RMSE vs TEST RMSE
# ============================================================

final_path = RESULTS_DIR / "final_test_results_regression.csv"

if final_path.exists():
    final_df = pd.read_csv(final_path).sort_values("Test RMSE")
    positions = np.arange(len(final_df))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(positions - width / 2, final_df["CV RMSE"], width,
           label="Cross-validation (training data)", color="#9aa5b1")
    ax.bar(positions + width / 2, final_df["Test RMSE"], width,
           label="Test set (final)", color="#e07b39")
    ax.set_xticks(positions)
    ax.set_xticklabels(final_df["Model"], rotation=15)
    ax.set_ylabel("RMSE (lower is better)")
    ax.set_title("Cross-Validation vs Final Test RMSE (tuned models)")
    ax.legend()
    save_figure("fig3_cv_vs_test_rmse")
else:
    print("final_test_results_regression.csv not found: run "
          "final_evaluation_regression.py first.")


# ============================================================
# 4-7. DEPLOYED MODEL ON THE TEST SET
# ============================================================

best_path = ARTIFACTS_DIR / "regression_best.joblib"

if not best_path.exists():
    print("regression_best.joblib not found: skipping the model figures.")
    sys.exit()

model = joblib.load(best_path)

X_test = prepare_features(pd.read_csv(REGRESSION_ROOT / "X_test.csv"))
y_test = pd.read_csv(REGRESSION_ROOT / "y_test.csv").squeeze("columns")

predictions = model.predict(X_test)
residuals = y_test.values - predictions

# ---- 4. Predicted vs actual ----
plt.figure(figsize=(6, 6))
plt.hexbin(y_test, predictions, gridsize=60, cmap="Blues", mincnt=1, bins="log")
limit = [0, max(y_test.max(), predictions.max())]
plt.plot(limit, limit, "r--", label="Perfect prediction")
plt.xlabel("Actual ADR")
plt.ylabel("Predicted ADR")
plt.title("Predicted vs Actual ADR (test set)")
plt.legend()
save_figure("fig4_predicted_vs_actual")

# ---- 5. Residuals ----
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(residuals, bins=80, ax=axes[0])
axes[0].axvline(0, color="red", linestyle="--")
axes[0].set_xlabel("Residual (actual - predicted)")
axes[0].set_title("Distribution of Residuals")

axes[1].scatter(predictions, residuals, s=4, alpha=0.3)
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set_xlabel("Predicted ADR")
axes[1].set_ylabel("Residual")
axes[1].set_title("Residuals vs Predicted ADR")
save_figure("fig5_residuals")

# ---- 6. Error heatmap: arrival month x room type ----
errors = X_test[["ArrivalDateMonth", "ReservedRoomType"]].copy()
errors["abs_error"] = np.abs(residuals)

months = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
mean_error = errors.pivot_table(index="ReservedRoomType",
                                columns="ArrivalDateMonth",
                                values="abs_error", aggfunc="mean")
count = errors.pivot_table(index="ReservedRoomType",
                           columns="ArrivalDateMonth",
                           values="abs_error", aggfunc="count")

mean_error = mean_error.reindex(columns=months)
count = count.reindex(columns=months)
mean_error = mean_error.where(count >= 10)       # hide cells with very few bookings

plt.figure(figsize=(12, 4.5))
sns.heatmap(mean_error, annot=True, fmt=".0f", cmap="YlOrRd",
            cbar_kws={"label": "Mean absolute error"})
plt.title("Where Does the Model Make Larger Errors? (test set, cells with 10+ bookings)")
plt.xlabel("Arrival month")
plt.ylabel("Reserved room type")
save_figure("fig6_error_heatmap_month_room")

# ---- 7. Feature importance (tree models) or coefficients (linear) ----
step = model.named_steps["model"]
names = model.named_steps["preprocessing"].get_feature_names_out()
names = [n.split("__", 1)[-1] for n in names]

if hasattr(step, "feature_importances_"):
    values, label = step.feature_importances_, "Importance"
elif hasattr(step, "coef_"):
    values, label = np.abs(step.coef_), "Absolute coefficient"
else:
    values = None
    print("This model type has no feature importances: skipping figure 7.")

if values is not None:
    top = pd.Series(values, index=names).sort_values().tail(15)
    plt.figure(figsize=(8, 6))
    top.plot(kind="barh")
    plt.xlabel(label)
    plt.title("Top 15 Features of the Deployed Model")
    save_figure("fig7_feature_importance")

print("\nAll figures are in results/figures/")