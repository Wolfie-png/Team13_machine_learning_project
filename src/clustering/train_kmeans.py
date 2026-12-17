
# Import the required libraries.
from pathlib import Path
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.cluster import KMeans


# Get the main project folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Set the data and artifacts paths.
DATA_PATH = PROJECT_ROOT / "data" / "originaldataset.csv"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


# Read the original dataset.
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()


# Clean text values.
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# Replace NULL strings and empty values with NaN.
df = df.replace(["NULL", ""], pd.NA)


# Remove duplicate rows.
df = df.drop_duplicates().reset_index(drop=True)


# Select the features used for clustering.
selected_features = [
    "LeadTime", "Adults", "Children", "Babies",
    "StaysInWeekNights", "StaysInWeekendNights",
    "MarketSegment", "CustomerType", "Meal", "ReservedRoomType"
]

df_cluster = df[selected_features].copy()


# Fill missing Children values using the mode.
children_mode = df["Children"].mode()[0]
df_cluster["Children"] = df_cluster["Children"].fillna(children_mode)


# Create the engineered features.
df_cluster["TotalKids"] = (
    df_cluster["Children"] + df_cluster["Babies"]
)

df_cluster["TotalNights"] = (
    df_cluster["StaysInWeekNights"]
    + df_cluster["StaysInWeekendNights"]
)


# Select the final numerical and categorical features.
NUM_FEATURES = [
    "LeadTime", "Adults", "TotalKids", "TotalNights"
]

CAT_FEATURES = [
    "MarketSegment", "CustomerType", "Meal", "ReservedRoomType"
]

df_cluster = df_cluster[NUM_FEATURES + CAT_FEATURES].copy()


# Remove invalid bookings.
df_cluster = df_cluster[
    (df_cluster["TotalNights"] > 0) &
    ((df_cluster["Adults"] + df_cluster["TotalKids"]) > 0) &
    (df_cluster[NUM_FEATURES] >= 0).all(axis=1)
].copy()


# Prepare the preprocessing steps.
preprocessor = ColumnTransformer([
    ("num", MinMaxScaler(), NUM_FEATURES),
    ("cat", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ), CAT_FEATURES)
])


# Fit the preprocessor on the cleaned data.
X = preprocessor.fit_transform(df_cluster)


# Train the final K-Means model.
kmeans_model = KMeans(
    n_clusters=7,
    n_init=10,
    random_state=42
)

kmeans_model.fit(X)


# Create the artifacts folder if it does not exist.
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


# Save the trained model and preprocessing objects.
joblib.dump(kmeans_model, ARTIFACT_DIR / "kmeans.joblib")
joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")

joblib.dump({
    "children_mode": children_mode,
    "source_features": selected_features,
    "numerical_features": NUM_FEATURES,
    "categorical_features": CAT_FEATURES
}, ARTIFACT_DIR / "feature_config.joblib")


print("K-Means training completed successfully.")
print("Training rows:", len(df_cluster))
print("Number of clusters:", kmeans_model.n_clusters)
print("Artifacts saved in:", ARTIFACT_DIR)
