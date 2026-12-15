
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "artifacts" / "classification_final_pipeline.joblib"
OPTIONS_PATH = PROJECT_ROOT / "outputs" / "classification_app_options.json"

# Page configuration
st.set_page_config(
    page_title="Booking Cancellation Prediction",
    page_icon="🏨",
    layout="wide"
)

st.title("Booking Cancellation Prediction")
st.write(
    "Enter booking details to predict whether a hotel booking "
    "is likely to be canceled."
)

# Load model and options
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_options():
    with open(OPTIONS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    options = load_options()
except Exception as e:
    st.error(f"Could not load the model or options: {e}")
    st.stop()

st.success("Classification model loaded successfully!")

# Features
NUMERICAL_FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled"
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "CustomerType",
    "Agent",
    "Company"
]

# Booking information
st.subheader("Booking Information")

input_data = {}

with st.form("classification_form"):

    st.markdown("### Numerical Information")

    columns = st.columns(3)

    for i, feature in enumerate(NUMERICAL_FEATURES):
        info = options["numeric"][feature]

        with columns[i % 3]:
            input_data[feature] = st.number_input(
                feature,
                min_value=float(info["min"]),
                max_value=float(info["max"]),
                value=float(info["default"])
            )

    st.markdown("### Categorical Information")

    columns = st.columns(3)

    for i, feature in enumerate(CATEGORICAL_FEATURES):
        info = options["categorical"][feature]
        values = info["values"]

        if not values:
            st.error(f"No available options for {feature}")
            st.stop()

        default = info["default"]
        default_index = values.index(default) if default in values else 0

        with columns[i % 3]:
            input_data[feature] = st.selectbox(
                feature,
                options=values,
                index=default_index
            )

    submitted = st.form_submit_button(
        "Predict Cancellation",
        type="primary",
        width="stretch"
    )

# Prediction
if submitted:

    input_df = pd.DataFrame([input_data])

    try:
        prediction = model.predict(input_df)[0]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == 1:
            st.warning("This booking is predicted to be CANCELED.")
        else:
            st.success("This booking is predicted NOT to be canceled.")

        # Prediction probabilities
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(input_df)[0]

            probability_df = pd.DataFrame({
                "Result": ["Not Canceled", "Canceled"],
                "Probability (%)": [
                    probabilities[0] * 100,
                    probabilities[1] * 100
                ]
            })

            st.write("### Prediction Probabilities")

            st.bar_chart(
                probability_df.set_index("Result"),
                y="Probability (%)"
            )

            for _, row in probability_df.iterrows():
                st.write(
                    f"**{row['Result']}: "
                    f"{row['Probability (%)']:.2f}%**"
                )

    except Exception as e:
        st.error(f"Prediction failed: {e}")
