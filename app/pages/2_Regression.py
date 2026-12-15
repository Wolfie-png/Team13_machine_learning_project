# youll need to have the best regression model saved in artifacts/regression_best.joblib for this to work
import importlib.util
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REG = PROJECT_ROOT / "src" / "regression"
RESULTS = REG / "results"
FIGS = RESULTS / "figures"

MODEL_PATHS = [PROJECT_ROOT / "artifacts" / "regression_best.joblib",
               REG / "artifacts" / "regression_best.joblib"]

INPUT_COLUMNS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies",
    "Meal", "Country", "MarketSegment", "DistributionChannel",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "ReservedRoomType", "DepositType", "Agent", "CustomerType",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests",
]
CATEGORICAL = ["ArrivalDateMonth", "Meal", "Country", "MarketSegment",
               "DistributionChannel", "ReservedRoomType", "DepositType",
               "Agent", "CustomerType"]

st.set_page_config(page_title="ADR Prediction", page_icon="💰", layout="wide")
st.title("ADR Prediction (Regression)")


@st.cache_resource
def load_model():
    for p in MODEL_PATHS:
        if p.exists():
            return joblib.load(p)
    raise FileNotFoundError("regression_best.joblib not found in artifacts/")


@st.cache_resource
def load_prepare_features():
    spec = importlib.util.spec_from_file_location(
        "reg_prep", REG / "preprocessing" / "preprocessing_Hla1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.prepare_features


@st.cache_data
def load_options():
    X = load_prepare_features()(pd.read_csv(REG / "X_train.csv"))
    opts = {}
    for c in INPUT_COLUMNS:
        if c in CATEGORICAL:
            vals = sorted(X[c].dropna().astype(str).unique())
            default = X[c].dropna().astype(str).mode()[0]
            opts[c] = {"values": vals, "default": default}
        else:
            s = X[c].dropna()
            opts[c] = {"min": float(s.min()), "max": float(s.max()),
                       "default": float(s.median())}
    return opts


try:
    model = load_model()
    prepare_features = load_prepare_features()
    options = load_options()
except Exception as e:
    st.error(f"Could not load the regression model: {e}")
    st.stop()

tab_predict, tab_compare = st.tabs(["Predict ADR", "Models & Tuning"])

# ---------- Tab 1: prediction ----------
with tab_predict:
    with st.form("adr_form"):
        data = {}
        cols = st.columns(3)
        for i, c in enumerate(INPUT_COLUMNS):
            with cols[i % 3]:
                o = options[c]
                if c in CATEGORICAL:
                    data[c] = st.selectbox(
                        c, o["values"], index=o["values"].index(o["default"]))
                else:
                    data[c] = st.number_input(
                        c, min_value=o["min"], max_value=o["max"], value=o["default"])
        submitted = st.form_submit_button("Predict ADR", type="primary")

    if submitted:
        row = prepare_features(pd.DataFrame([data]))
        adr = max(float(model.predict(row)[0]), 0.0)
        st.metric("Predicted ADR", f"{adr:,.2f}")

# ---------- Tab 2: comparisons ----------
with tab_compare:
    final = pd.read_csv(RESULTS / "final_test_results_regression.csv")
    st.subheader("Final test results")
    st.dataframe(final, use_container_width=True)

    allres = pd.read_csv(RESULTS / "baseline_vs_tuned_regression_all.csv")
    st.subheader("Baseline vs tuned (5-fold CV)")
    st.dataframe(allres[["Model", "Config", "RMSE Mean", "MAE Mean", "R2 Mean"]],
                 use_container_width=True)
    st.subheader("Best Optuna parameters")
    st.dataframe(allres[allres["Config"] == "Tuned"][["Model", "Trials", "Best Params"]],
                 use_container_width=True)

    for f in ["fig1_baseline_vs_tuned_rmse.png", "fig3_cv_vs_test_rmse.png",
              "fig4_predicted_vs_actual.png", "fig7_feature_importance.png"]:
        st.image(str(FIGS / f))


# Why 23 features?
# ADR: the target, so it can't be an input.
# Hotel: constant, since this is only the City Hotel (H2) data.
# IsCanceled, ReservationStatus, ReservationStatusDate: these are only known after the booking outcome, so using them would be leakage.
# AssignedRoomType, BookingChanges, DaysInWaitingList: these also happen after booking, so they're not known at booking time.
# Company: dropped in our preprocessing, because it's almost entirely missing.