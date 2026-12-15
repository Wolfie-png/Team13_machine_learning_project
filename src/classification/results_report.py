from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "outputs"

COLS = ["model", "stage", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "f1_std", "cv_eval_s", "tuning_s"]
ROWS = [
    ["Logistic Regression", "baseline", .7757, .7781, .6467, .7062, .8619, .8374, .0262, 30.8, None],
    ["Logistic Regression", "tuned", .7720, .7251, .7303, .7276, .8630, .8355, .0233, 24.2, 86.0],
    ["Random Forest", "baseline", .8118, .8159, .7089, .7585, .9051, .8850, .0200, 176.6, None],
    ["Random Forest", "tuned", .8181, .8077, .7403, .7723, .9120, .8945, .0210, 358.6, 26753.5],
    ["XGBoost", "baseline", .8132, .8134, .7162, .7614, .9089, .8910, .0257, 27.1, None],
    ["XGBoost", "tuned", .8204, .8187, .7311, .7723, .9130, .8952, .0218, 42.1, 907.0],
    ["MLP", "baseline", .7893, .7596, .7296, .7440, .8862, .8690, .0097, 339.9, None],
    ["MLP", "tuned", .8062, .8048, .7104, .7543, .9001, .8831, .0154, 232.2, 2336.8],
    ["Logistic Regression + PCA", "default", .7635, .7657, .6232, .6870, .8479, .8212, .0302, None, None],
    ["Logistic Regression + LDA", "default", .7700, .7658, .6460, .7006, .8581, .8304, .0266, None, None],
    ["XGBoost + PCA", "default", .7900, .7844, .6846, .7311, .8864, .8644, .0259, None, None],
    ["XGBoost + LDA", "default", .7673, .7591, .6483, .6991, .8554, .8291, .0235, None, None],
]
df = pd.DataFrame(ROWS, columns=COLS)
df.to_csv(OUT / "classification_results.csv", index=False)

# Chart 1: baseline vs tuned, F1 and recall
main = df[df["stage"].isin(["baseline", "tuned"])]
models = ["Logistic Regression", "Random Forest", "XGBoost", "MLP"]
x = np.arange(len(models))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, metric in zip(axes, ["f1", "recall"]):
    for i, stage in enumerate(["baseline", "tuned"]):
        vals = [main[(main.model == m) & (main.stage == stage)][metric].iloc[0] for m in models]
        ax.bar(x + (i - 0.5) * 0.35, vals, 0.35, label=stage)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=10)
    ax.set_ylim(0.6, 0.8)
    ax.set_title(f"{metric.upper()}: baseline vs tuned (5-fold group CV)")
    ax.legend()
plt.tight_layout()
plt.savefig(OUT / "classification_baseline_vs_tuned.png", dpi=150)
plt.close()

# Chart 2: original vs PCA vs LDA, F1
reps = {"Original": [0.7062, 0.7614], "PCA (95%)": [0.6870, 0.7311], "LDA (1 comp.)": [0.7006, 0.6991]}
fig, ax = plt.subplots(figsize=(7, 4))
for i, (rep, vals) in enumerate(reps.items()):
    ax.bar(np.arange(2) + (i - 1) * 0.25, vals, 0.25, label=rep)
ax.set_xticks(np.arange(2))
ax.set_xticklabels(["Logistic Regression", "XGBoost"])
ax.set_ylim(0.6, 0.8)
ax.set_ylabel("F1 (5-fold group CV)")
ax.set_title("Original vs PCA vs LDA features")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "classification_pca_lda_comparison.png", dpi=150)
plt.close()

# Chart 3: confusion matrix of the final model on the test set
cm = np.array([[8139, 1109], [1822, 4601]])
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, str(v), ha="center", va="center", fontsize=14)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Not canceled", "Canceled"])
ax.set_yticklabels(["Not canceled", "Canceled"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Final XGBoost: test-set confusion matrix")
plt.tight_layout()
plt.savefig(OUT / "classification_test_confusion_matrix.png", dpi=150)
plt.close()

print(df[["model", "stage", "f1", "roc_auc"]].to_string(index=False))
print("Saved CSV and 3 charts to", OUT)