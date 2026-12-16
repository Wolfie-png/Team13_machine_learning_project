"""
Summary page: final results of Classification, Regression and Clustering,
including every model that was compared.
It only READS saved files. Nothing is trained here.
"""
import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Summary", page_icon="📊", layout="wide")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
ART = ROOT / "artifacts"
REG_RESULTS = ROOT / "src" / "regression" / "results"
REG_FIGS = REG_RESULTS / "figures"


# ============================================================
# Helpers
# ============================================================
@st.cache_data
def read_csv(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def read_text(path):
    path = Path(path)
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8", errors="replace")


@st.cache_data
def read_json(path):
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rel(path):
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def show_df(df, missing_path):
    if df is None:
        st.warning(f"Missing file: {rel(missing_path)}")
    else:
        num = df.select_dtypes("number").columns
        st.dataframe(df.round({c: 4 for c in num}), hide_index=True)


def csv_block(title, path, expanded=False):
    with st.expander(title, expanded=expanded):
        show_df(read_csv(path), path)


def show_img(path, caption):
    if Path(path).exists():
        st.image(str(path), caption=caption)
    else:
        st.warning(f"Missing file: {rel(path)}")


def grab_metric(text, name):
    """Find 'name ... number' in a text report, e.g. 'accuracy: 0.8130'."""
    m = re.search(rf"{name}\D{{0,25}}?(\d+\.\d+)", text, flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


# ============================================================
# Load everything once
# ============================================================
cls_text = read_text(OUT / "classification_test_results.txt")
cls_metrics = {}
if cls_text:
    for key, label in [("accuracy", "Accuracy"), ("precision", "Precision"),
                       ("recall", "Recall"), ("f1", "F1-score"),
                       ("roc_auc", "ROC-AUC")]:
        value = grab_metric(cls_text, key)
        if value is None and key == "roc_auc":
            value = grab_metric(cls_text, "roc.auc")
        if value is not None:
            cls_metrics[label] = value

reg_final = read_csv(REG_RESULTS / "final_test_results_regression.csv")
reg_best = None
if reg_final is not None and len(reg_final):
    if "Selected" in reg_final.columns:
        flag = reg_final["Selected"].astype(str).str.lower() == "true"
        if flag.any():
            reg_best = reg_final[flag].iloc[0]
    if reg_best is None and "Test RMSE" in reg_final.columns:
        reg_best = reg_final.sort_values("Test RMSE").iloc[0]

full = read_csv(OUT / "kmeans_full_clusters.csv")
tuning = read_csv(OUT / "kmeans_tuning.csv")
k_value, k_row = None, None
try:
    km = joblib.load(ART / "kmeans.joblib")
    k_value = int(km.n_clusters)
    if tuning is not None and "K" in tuning.columns:
        match = tuning[tuning["K"] == k_value]
        if len(match):
            k_row = match.iloc[0]
except Exception as error:
    st.warning(f"Could not read the saved K-Means model: {error}")


# ============================================================
# Header
# ============================================================
st.title("📊 Project Summary")
st.write(
    "Results of the three machine-learning tasks on the City Hotel booking "
    "data. Each task uses its own metrics, so the results are shown side by "
    "side and are not ranked against each other."
)

# ============================================================
# 1. Selected model per task
# ============================================================
st.header("1. Selected model for each task")
c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Classification")
    st.caption("Target: IsCanceled. Final model: tuned XGBoost.")
    if cls_metrics:
        for label, value in cls_metrics.items():
            st.metric(label, f"{value:.4f}")
    else:
        st.warning("Could not read outputs/classification_test_results.txt")

with c2:
    st.subheader("Regression")
    if reg_best is not None:
        st.caption(f"Target: ADR. Final model: {reg_best.get('Model', 'selected model')}.")
        for col, label in [("Test MAE", "Test MAE"), ("Test RMSE", "Test RMSE"),
                           ("Test R2", "Test R²")]:
            if col in reg_best.index:
                st.metric(label, f"{float(reg_best[col]):.4f}")
    else:
        st.warning("Missing src/regression/results/final_test_results_regression.csv")

with c3:
    st.subheader("Clustering")
    st.caption("No target. Final algorithm: K-Means.")
    if k_value is not None:
        st.metric("Number of clusters", k_value)
    if k_row is not None:
        if "Silhouette" in k_row.index:
            st.metric("Silhouette (higher is better)", f"{k_row['Silhouette']:.4f}")
        if "DBI" in k_row.index:
            st.metric("Davies-Bouldin (lower is better)", f"{k_row['DBI']:.4f}")

st.caption(
    "MAE is the average absolute error in ADR units. RMSE penalises large "
    "errors more. R² is the share of ADR variance explained by the model."
)
st.divider()

# ============================================================
# 2. Classification: all models
# ============================================================
st.header("2. Classification: all results")

st.subheader("Final test-set report")
if cls_text is None:
    st.warning("Missing file: outputs/classification_test_results.txt")
else:
    st.code(cls_text, language="text")

a, b = st.columns(2)
with a:
    show_img(OUT / "classification_test_confusion_matrix.png", "Test confusion matrix")
with b:
    show_img(OUT / "classification_test_roc.png", "Test ROC curve")

st.subheader("Model comparison")
show_df(read_csv(OUT / "classification_results.csv"),
        OUT / "classification_results.csv")
show_img(OUT / "classification_baseline_vs_tuned.png", "Baseline vs tuned")

with st.expander("Tuning summary (JSON)"):
    data = read_json(OUT / "classification_tuning_summary.json")
    if data is None:
        st.warning("Missing file: outputs/classification_tuning_summary.json")
    else:
        st.json(data)

with st.expander("Baseline results (text)"):
    txt = read_text(OUT / "classification_baseline_results.txt")
    if txt is None:
        st.warning("Missing file: outputs/classification_baseline_results.txt")
    else:
        st.code(txt, language="text")

with st.expander("Tuning log (text)"):
    txt = read_text(OUT / "classification_tuning_log.txt")
    if txt is None:
        st.warning("Missing file: outputs/classification_tuning_log.txt")
    else:
        st.code(txt, language="text")

show_img(OUT / "classification_pca_lda_comparison.png",
         "Original vs PCA vs LDA")
st.divider()

# ============================================================
# 3. Regression: all models
# ============================================================
st.header("3. Regression: all results")

st.subheader("Final test results (all tuned models)")
show_df(reg_final, REG_RESULTS / "final_test_results_regression.csv")
if reg_final is not None and len(reg_final) < 3:
    st.info("Only a few models are listed. Restore the team's original file "
            "with: git checkout -- src/regression/results")

if reg_final is not None and "Model" in reg_final.columns:
    chart_cols = [c for c in ["Test RMSE", "Test MAE"] if c in reg_final.columns]
    if chart_cols:
        st.caption("Test error by model (lower is better)")
        st.bar_chart(reg_final.set_index("Model")[chart_cols])

st.subheader("Baseline vs tuned (5-fold cross-validation)")
allres = read_csv(REG_RESULTS / "baseline_vs_tuned_regression_all.csv")
if allres is None:
    st.warning("Missing file: src/regression/results/baseline_vs_tuned_regression_all.csv")
else:
    keep = [c for c in ["Model", "Config", "RMSE Mean", "MAE Mean", "R2 Mean"]
            if c in allres.columns]
    show_df(allres[keep], "")

selected_info = read_json(REG_RESULTS / "selected_regression_model.json")
with st.expander("Selected model information"):
    if selected_info is None:
        st.warning("Missing file: src/regression/results/selected_regression_model.json")
    else:
        st.json(selected_info)

csv_block("Best Optuna parameters",
          REG_RESULTS / "baseline_vs_tuned_regression_all.csv")
csv_block("Baseline results: KNN and XGBoost",
          REG_RESULTS / "baseline_regression_hla_results.csv")
csv_block("Baseline results: Linear, Decision Tree and Random Forest",
          REG_RESULTS / "baseline_regression_results_fatema.csv")
csv_block("Tuned results: KNN and XGBoost",
          REG_RESULTS / "tuned_regression_hla_results.csv")
csv_block("Tuned results: Ridge, Decision Tree and Random Forest",
          REG_RESULTS / "tuned_regression_results_fatema.csv")
csv_block("PCA experiment", REG_RESULTS / "pca_regression_results.csv")

st.subheader("Figures")
fig_names = [
    ("fig1_baseline_vs_tuned_rmse.png", "Baseline vs tuned RMSE"),
    ("fig3_cv_vs_test_rmse.png", "Cross-validation vs test RMSE"),
    ("fig4_predicted_vs_actual.png", "Predicted vs actual ADR"),
    ("fig7_feature_importance.png", "Feature importance"),
]
left, right = st.columns(2)
for i, (name, caption) in enumerate(fig_names):
    with (left if i % 2 == 0 else right):
        show_img(REG_FIGS / name, caption)
st.divider()

# ============================================================
# 4. Clustering: all algorithms
# ============================================================
st.header("4. Clustering: all results")

st.subheader("Final selection")
show_df(read_csv(OUT / "final_selection.csv"), OUT / "final_selection.csv")

st.subheader("Baseline vs optimized (K-Means, Agglomerative, DBSCAN)")
show_df(read_csv(OUT / "baseline_vs_optimized.csv"),
        OUT / "baseline_vs_optimized.csv")

st.subheader("Fair comparison on the same 5,000 bookings")
show_df(read_csv(OUT / "fair_comparison.csv"), OUT / "fair_comparison.csv")

csv_block("K-Means: K = 2 to 10", OUT / "kmeans_tuning.csv")
csv_block("Agglomerative search", OUT / "agg_tuning.csv")
csv_block("DBSCAN search", OUT / "dbscan_tuning.csv")

if full is not None and "Cluster" in full.columns:
    st.subheader("K-Means cluster sizes")
    sizes = (full["Cluster"].value_counts().sort_index()
             .rename_axis("Cluster").reset_index(name="Bookings"))
    sizes["Share_%"] = sizes["Bookings"] / sizes["Bookings"].sum() * 100
    left, right = st.columns(2)
    with left:
        st.dataframe(sizes.round(2), hide_index=True)
    with right:
        st.bar_chart(sizes.set_index("Cluster")["Bookings"])
    st.caption(f"{len(full):,} bookings used for clustering after cleaning.")
else:
    st.warning("Missing file: outputs/kmeans_full_clusters.csv")

st.info("See the Clustering page for segment profiles, the PCA views and "
        "the dendrogram.")
st.divider()

# ============================================================
# 5. Conclusions
# ============================================================
st.header("5. Overall conclusions")

lines = []
if cls_metrics:
    parts = ", ".join(f"{k} {v:.4f}" for k, v in cls_metrics.items())
    lines.append(f"- **Classification:** the final model predicts cancellations "
                 f"on the held-out test set with {parts}.")
if reg_best is not None and "Test MAE" in reg_best.index:
    lines.append(
        f"- **Regression:** the final {reg_best.get('Model', 'model')} predicts ADR "
        f"with a test MAE of {float(reg_best['Test MAE']):.2f} and RMSE of "
        f"{float(reg_best['Test RMSE']):.2f}, explaining "
        f"{float(reg_best['Test R2']) * 100:.1f}% of the variation in ADR."
    )
if k_value is not None:
    sil = f", Silhouette {k_row['Silhouette']:.3f}" if k_row is not None and "Silhouette" in k_row.index else ""
    lines.append(
        f"- **Clustering:** K-Means found {k_value} booking segments{sil}. "
        "It was chosen because it trains on all bookings, can assign new "
        "bookings, and leaves none unassigned."
    )
lines.append(
    "- **Limitations:** the clustering metrics come from a sample of up to "
    "5,000 bookings, and the 2D PCA plots keep only part of the variance, so "
    "overlap in a plot does not prove the clusters overlap."
)
st.markdown("\n".join(lines))