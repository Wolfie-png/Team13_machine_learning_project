# to run the gui, in the terminal type: py -m streamlit run app/Home.py
import streamlit as st
import pandas as pd
import plotly.express as px
st.set_page_config(
    page_title="Hotel Booking ML System",
    page_icon="🏨",
    layout="wide"
)

st.title("🏨 Hotel Booking Prediction System")

st.write(
    "Welcome to our Machine Learning application!"
)

st.markdown("""
This application uses Machine Learning techniques
to analyze hotel booking data and generate predictions.
""")

st.divider()

st.header("Our Machine Learning Tasks")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Classification")
    st.write("Predict whether a hotel booking will be cancelled.")

with col2:
    st.subheader("Regression")
    st.write("Predict the Average Daily Rate (ADR).")

with col3:
    st.subheader("Clustering")
    st.write("Discover groups of similar hotel bookings.")

st.divider()

st.header("Project Overview")

st.write("""
Our goal is to apply Machine Learning algorithms to hotel booking
data, explore patterns, and provide useful predictions.
""")

st.info(
    "Use the navigation menu on the left to explore the different pages."
)
st.divider()
st.header("Dataset Overview")

df = pd.read_csv("data/originaldataset.csv")

st.subheader("Booking Statistics")

total_bookings = len(df)

canceled_bookings = (
    df["ReservationStatus"].str.strip() == "Canceled"
).sum()

completed_bookings = (
    df["ReservationStatus"].str.strip() == "Check-Out"
).sum()
cancellation_rate = (canceled_bookings / total_bookings) * 100

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Bookings", f"{total_bookings:,}")

with col2:
    st.metric("Canceled Bookings", f"{canceled_bookings:,}")

with col3:
    st.metric("Completed Bookings", f"{completed_bookings:,}")

st.metric(
    "Cancellation Rate",
    f"{cancellation_rate:.2f}%"
)
st.divider()
st.subheader("Booking Status Distribution")

status_counts = (
    df["ReservationStatus"]
    .str.strip()
    .value_counts()
    .rename_axis("Status")
    .reset_index(name="Bookings")
)

fig = px.pie(
    status_counts,
    names="Status",
    values="Bookings",
    hole=0.4,
    title="Distribution of Hotel Booking Status"
)

fig.update_traces(
    textinfo="percent+label",
    hovertemplate="%{label}<br>Bookings: %{value:,}<br>Percentage: %{percent}<extra></extra>"
)

st.plotly_chart(fig, use_container_width=True)
st.divider()
st.subheader("Bookings by Year")

year_counts = (
    df["ArrivalDateYear"]
    .value_counts()
    .sort_index()
    .reset_index()
)

year_counts.columns = ["Year", "Bookings"]

fig_year = px.bar(
    year_counts,
    x="Year",
    y="Bookings",
    text="Bookings",
    title="Number of Bookings per Year",
    labels={
        "Year": "Arrival Year",
        "Bookings": "Number of Bookings"
    }
)

fig_year.update_traces(
    texttemplate="%{text:,}",
    textposition="outside"
)

st.plotly_chart(fig_year, use_container_width=True)
st.divider()
st.subheader("Bookings by Month")

month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_counts = (
    df["ArrivalDateMonth"]
    .value_counts()
    .reindex(month_order)
    .reset_index()
)

monthly_counts.columns = ["Month", "Bookings"]

fig_month = px.bar(
    monthly_counts,
    x="Month",
    y="Bookings",
    title="Number of Bookings per Month",
    labels={
        "Month": "Arrival Month",
        "Bookings": "Number of Bookings"
    }
)

st.plotly_chart(fig_month, use_container_width=True)
df = pd.read_csv("data/originaldataset.csv")


st.write(df.columns.tolist())
st.write("Dataset shape:", df.shape)

st.subheader("Preview")
num_rows = st.slider("Number of rows to preview", 5, 50, 5)
st.dataframe(df.head(num_rows))

st.subheader("Dataset Information")
col1, col2 = st.columns(2)

with col1:
    st.metric("Number of Rows", df.shape[0])

with col2:
    st.metric("Number of Columns", df.shape[1])