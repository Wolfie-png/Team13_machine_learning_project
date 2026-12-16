"""
Clustering page: shows the clustering analysis and predicts the segment
of a new booking. It only READS saved files. Nothing is trained here.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Clustering", layout="wide")

# All paths come from this file's location, so it runs from any folder.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "outputs"
ARTIFACT_DIR = REPO_ROOT / "artifacts"

NUM_DEFAULT = ["LeadTime", "Adults", "TotalKids", "TotalNights"]
CAT_DEFAULT = ["MarketSegment", "CustomerType", "Meal", "ReservedRoomType"]


# ============================================================
# Helpers
# ============================================================

@st.cache_data
def load_csv(name):
    path = OUTPUT_DIR / name
    return pd.read_csv(path) if path.exists() else None


def show_table(name):
    df = load_csv(name)
    if df is None:
        st.warning(f"Missing file: outputs/{name}")
    else:
        st.dataframe(df.round(3), hide_index=True)


def show_image(name, caption):
    path = OUTPUT_DIR / name
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.warning(f"Missing file: outputs/{name}")


@st.cache_data
def build_profile():
    """Summarise every cluster from the full K-Means result."""
    df = load_csv("kmeans_full_clusters.csv")
    if df is None:
        return None, None

    g = df.groupby("Cluster")
    profile = pd.DataFrame({
        "Bookings": g.size(),
        "Share_%": g.size() / len(df) * 100,
        "Avg_LeadTime": g["LeadTime"].mean(),
        "Avg_Adults": g["Adults"].mean(),
        "Avg_TotalNights": g["TotalNights"].mean(),
        "With_Kids_%": g["TotalKids"].apply(lambda s: (s > 0).mean() * 100),
        "Top_MarketSegment": g["MarketSegment"].agg(lambda s: s.mode()[0]),
        "Top_CustomerType": g["CustomerType"].agg(lambda s: s.mode()[0]),
        "Top_Meal": g["Meal"].agg(lambda s: s.mode()[0]),
        "Top_RoomType": g["ReservedRoomType"].agg(lambda s: s.mode()[0]),
    })
    # Short name built from the data, not typed by hand.
    profile["Segment"] = (
        "Cluster " + profile.index.astype(str) + ": "
        + profile["Top_MarketSegment"] + " / "
        + profile["Top_Meal"] + " / room " + profile["Top_RoomType"]
    )
    return df, profile.reset_index()


@st.cache_resource
def load_models():
    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    km = joblib.load(ARTIFACT_DIR / "kmeans.joblib")
    cfg = joblib.load(ARTIFACT_DIR / "feature_config.joblib")
    return pre, km, cfg


# ============================================================
# Page header
# ============================================================

st.title("Booking Segments (Clustering)")
st.write(
    "Unsupervised grouping of City Hotel bookings into natural customer "
    "segments. No target label is used, and no cancellation or outcome "
    "column is used to build or choose the clusters."
)

tab_overview, tab_k, tab_plots, tab_segments, tab_predict = st.tabs([
    "Overview and comparison", "Choosing K", "Visualizations",
    "Segment profiles", "Predict a segment",
])


# ============================================================
# Tab 1: overview and comparison
# ============================================================

with tab_overview:
    st.subheader("Features used")
    st.markdown(
        "- **Numeric (min-max scaled):** LeadTime, Adults, TotalKids, TotalNights\n"
        "- **Categorical (one-hot encoded):** MarketSegment, CustomerType, "
        "Meal, ReservedRoomType\n"
        "- **Left out:** IsCanceled, ReservationStatus and its date (final outcome); "
        "AssignedRoomType, BookingChanges, DaysInWaitingList (can change after "
        "booking); Country, Agent, Company (too many values or too many missing); "
        "arrival dates, so segments describe booking behaviour and not season; "
        "ADR (recorded price)."
    )
    st.caption(
        "Data cleaning for clustering: exact duplicate rows were removed, as were "
        "bookings with zero nights or zero guests (53,043 bookings remain)."
    )

    st.subheader("Baseline vs optimized")
    st.caption("Each algorithm is compared with itself, on its own training data. "
               "K-Means uses all bookings; Agglomerative and DBSCAN use a fixed "
               "random sample of 5,000 bookings.")
    show_table("baseline_vs_optimized.csv")

    st.subheader("Fair comparison on the same 5,000 bookings")
    show_table("fair_comparison.csv")

    st.info(
        "**Selected algorithm: K-Means.** It trains on the full dataset, can "
        "assign a new booking to a segment, and leaves no booking unassigned. "
        "DBSCAN shows a much higher Silhouette, but it produces many small "
        "groups and leaves about 15% of bookings out as noise, and noise is "
        "excluded from its metrics, so the numbers are not directly comparable. "
        "Silhouette is computed on a random sample of up to 5,000 bookings."
    )


# ============================================================
# Tab 2: choosing the number of clusters
# ============================================================

with tab_k:
    st.subheader("K-Means: trying K = 2 to 10")
    tuning = load_csv("kmeans_tuning.csv")
    if tuning is None:
        st.warning("Missing file: outputs/kmeans_tuning.csv")
    else:
        left, right = st.columns(2)
        with left:
            st.caption("Silhouette (higher is better) and Davies-Bouldin "
                       "(lower is better)")
            st.line_chart(tuning.set_index("K")[["Silhouette", "DBI"]])
        with right:
            st.caption("Inertia (elbow plot)")
            st.line_chart(tuning.set_index("K")[["Inertia"]])
        st.dataframe(tuning.round(3), hide_index=True)

    st.markdown(
        "**Selection rule:** among the K values where every cluster holds at "
        "least 5% of bookings, choose the highest Silhouette, with the lower "
        "Davies-Bouldin as tie-breaker. This 5% threshold is a design choice "
        "of this project, not an assignment requirement."
    )
    show_image("kmeans_elbow_metrics.png", "Elbow, Silhouette and DBI against K")

    with st.expander("Agglomerative search (linkage and K, on the 5,000 sample)"):
        show_table("agg_tuning.csv")
    with st.expander("DBSCAN search (eps and min_samples, on the 5,000 sample)"):
        show_table("dbscan_tuning.csv")


# ============================================================
# Tab 3: visualizations
# ============================================================

with tab_plots:
    st.subheader("Dendrogram (Agglomerative)")
    show_image("agglomerative_dendrogram.png",
               "Last 20 merged groups, on the 5,000-booking sample")

    st.subheader("2D PCA view of the clusters")
    st.caption("PCA is used only to draw the clusters in two dimensions. "
               "The two components keep about half of the variance, so "
               "overlap in the plot does not mean the clusters overlap in "
               "the original features.")
    c1, c2, c3 = st.columns(3)
    with c1:
        show_image("K-Means_pca.png", "K-Means")
    with c2:
        show_image("Agglomerative_pca.png", "Agglomerative")
    with c3:
        show_image("DBSCAN_pca.png", "DBSCAN (label -1 = noise)")


# ============================================================
# Tab 4: segment profiles
# ============================================================

with tab_segments:
    full, profile = build_profile()
    if profile is None:
        st.warning("Missing file: outputs/kmeans_full_clusters.csv")
    else:
        st.subheader(f"{len(profile)} segments found by K-Means")
        st.dataframe(profile.round(2), hide_index=True)

        chosen = st.selectbox("Look closer at one segment",
                              profile["Segment"].tolist())
        cluster_id = int(profile.loc[profile["Segment"] == chosen, "Cluster"].iloc[0])
        members = full[full["Cluster"] == cluster_id]

        a, b = st.columns(2)
        with a:
            st.caption("Market segment mix (%)")
            st.bar_chart(members["MarketSegment"].value_counts(normalize=True) * 100)
        with b:
            st.caption("Meal plan mix (%)")
            st.bar_chart(members["Meal"].value_counts(normalize=True) * 100)

        st.caption(
            "Segment names are generated from each cluster's most common "
            "channel, meal and room type. Cluster numbers belong to the saved "
            "K-Means model."
        )


# ============================================================
# Tab 5: predict the segment of a new booking
# ============================================================

with tab_predict:
    st.subheader("Which segment does a new booking belong to?")

    try:
        pre, km, cfg = load_models()
    except Exception as error:
        st.error(f"Could not load the saved clustering files from artifacts/: {error}")
        st.stop()

    num_cols = cfg.get("numerical_features", NUM_DEFAULT)
    cat_cols = cfg.get("categorical_features", CAT_DEFAULT)

    # Allowed category values come from the fitted preprocessor itself.
    encoder = pre.named_transformers_["cat"]
    options = {col: [str(v) for v in cats]
               for col, cats in zip(cat_cols, encoder.categories_)}

    with st.form("cluster_form"):
        c1, c2 = st.columns(2)
        with c1:
            lead_time = st.number_input("LeadTime (days before arrival)", 0, 700, 45)
            adults = st.number_input("Adults", 0, 4, 2)
            kids = st.number_input("TotalKids (children + babies)", 0, 10, 0)
            nights = st.number_input("TotalNights", 1, 60, 3)
        with c2:
            market = st.selectbox("MarketSegment", options["MarketSegment"],
                                  index=options["MarketSegment"].index("Online TA")
                                  if "Online TA" in options["MarketSegment"] else 0)
            customer = st.selectbox("CustomerType", options["CustomerType"],
                                    index=options["CustomerType"].index("Transient")
                                    if "Transient" in options["CustomerType"] else 0)
            meal = st.selectbox("Meal", options["Meal"],
                                index=options["Meal"].index("BB")
                                if "BB" in options["Meal"] else 0)
            room = st.selectbox("ReservedRoomType", options["ReservedRoomType"],
                                index=options["ReservedRoomType"].index("A")
                                if "A" in options["ReservedRoomType"] else 0)
        submitted = st.form_submit_button("Find segment")

    if submitted:
        if adults + kids < 1:
            st.error("A booking needs at least one guest.")
        else:
            booking = {
                "LeadTime": lead_time, "Adults": adults,
                "TotalKids": kids, "TotalNights": nights,
                "MarketSegment": market, "CustomerType": customer,
                "Meal": meal, "ReservedRoomType": room,
            }
            row = pd.DataFrame([booking])[num_cols + cat_cols]
            cluster_id = int(km.predict(pre.transform(row))[0])

            _, profile = build_profile()
            if profile is not None and cluster_id in profile["Cluster"].values:
                info = profile[profile["Cluster"] == cluster_id].iloc[0]
                st.success(f"This booking belongs to **{info['Segment']}**")
                st.write(
                    f"{info['Share_%']:.1f}% of bookings are in this segment. "
                    f"Typical stay: {info['Avg_TotalNights']:.1f} nights, "
                    f"average lead time {info['Avg_LeadTime']:.0f} days, "
                    f"{info['With_Kids_%']:.0f}% with children."
                )
            else:
                st.success(f"This booking belongs to cluster {cluster_id}")