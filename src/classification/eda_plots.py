
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.classification_loader import load_data

# Create output directory if it doesn't exist
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification_eda"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_chart(filename):
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


def plot_class_distribution(df):

    counts = df["IsCanceled"].value_counts().sort_index()

    plt.figure(figsize=(7, 5))

    bars = plt.bar(
        ["Not Canceled", "Canceled"],
        counts.values,
        color=["steelblue", "coral"]
    )

    plt.title("Hotel Booking Cancellation Distribution")
    plt.ylabel("Number of Bookings")

    for bar in bars:
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{bar.get_height():,.0f}",
            ha="center",
            va="bottom"
        )

    save_chart("01_class_distribution.png")


def plot_lead_time(df):

    bins = [-1, 7, 30, 90, 180, float("inf")]
    labels = [
        "0-7", "8-30", "31-90", "91-180", "181+"
    ]

    groups = pd.cut(
        df["LeadTime"],
        bins=bins,
        labels=labels
    )

    rates = (
        df.groupby(groups, observed=True)["IsCanceled"]
        .mean() * 100
    )

    plt.figure(figsize=(8, 5))
    plt.bar(rates.index.astype(str), rates.values, color="steelblue")

    plt.title("Cancellation Rate by Lead Time")
    plt.xlabel("Lead Time (Days)")
    plt.ylabel("Cancellation Rate (%)")
    plt.ylim(0, 100)

    for i, rate in enumerate(rates):
        plt.text(i, rate + 2, f"{rate:.1f}%", ha="center")

    save_chart("02_lead_time.png")


def plot_deposit_type(df):

    rates = (
        df.groupby("DepositType")["IsCanceled"]
        .mean()
        .sort_values(ascending=False) * 100
    )

    plt.figure(figsize=(8, 5))
    plt.bar(rates.index, rates.values, color="steelblue")

    plt.title("Cancellation Rate by Deposit Type")
    plt.xlabel("Deposit Type")
    plt.ylabel("Cancellation Rate (%)")
    plt.ylim(0, 110)

    for i, rate in enumerate(rates):
        plt.text(i, rate + 2, f"{rate:.1f}%", ha="center")

    save_chart("03_deposit_type.png")


def plot_market_segment(df):

    rates = (
        df.groupby("MarketSegment")["IsCanceled"]
        .mean()
        .sort_values(ascending=True) * 100
    )

    plt.figure(figsize=(10, 6))
    plt.barh(rates.index, rates.values, color="steelblue")

    plt.title("Cancellation Rate by Market Segment")
    plt.xlabel("Cancellation Rate (%)")
    plt.xlim(0, 110)

    for i, rate in enumerate(rates):
        plt.text(rate + 1, i, f"{rate:.1f}%", va="center")

    save_chart("04_market_segment.png")


def plot_numeric_distributions(df):

    columns = [
        "LeadTime", "StaysInWeekNights", "StaysInWeekendNights", "Adults",
        "Children", "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled",
    ]

    # Log y-axis so rare large values stay visible next to the big bars
    df[columns].hist(bins=30, figsize=(14, 8), log=True)

    plt.suptitle("Numeric Feature Distributions (log scale)")
    save_chart("05_numeric_distributions.png")


def plot_outliers(df):

    columns = ["LeadTime", "StaysInWeekNights", "StaysInWeekendNights", "PreviousCancellations"]

    df[columns].plot(kind="box", subplots=True, layout=(1, 4), figsize=(14, 5))

    plt.suptitle("Outliers in Numeric Features")
    save_chart("06_outliers.png")


def plot_missing_values(df):

    # Missing values are real NaNs plus the text "NULL" stored in Agent and Company
    missing = df.isna().sum() + (df == "NULL").sum()
    missing = missing[missing > 0].sort_values()

    plt.figure(figsize=(8, 4))
    plt.barh(missing.index, missing.values, color="steelblue")

    plt.title("Missing Values per Column (log scale)")
    plt.xlabel("Number of Bookings")
    plt.xscale("log")

    for i, count in enumerate(missing):
        plt.text(count, i, f" {count:,} ({count / len(df):.2%})", va="center")

    plt.xlim(1, missing.max() * 20)
    save_chart("07_missing_values.png")


def main():

    print("\n===== GENERATING CLASSIFICATION EDA PLOTS =====")

    df = load_data()

    plot_class_distribution(df)
    plot_lead_time(df)
    plot_deposit_type(df)
    plot_market_segment(df)
    plot_numeric_distributions(df)
    plot_outliers(df)
    plot_missing_values(df)

    print("\nAll seven charts generated successfully!")
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
