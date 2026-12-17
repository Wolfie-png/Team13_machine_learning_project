
# Import the required libraries.
from pathlib import Path
import joblib
import pandas as pd


# Get the main project folder path.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Set the folder that contains the saved clustering models.
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"


# Load the trained K-Means model.
# We load it once instead of training a new model for every booking.
kmeans = joblib.load(ARTIFACT_DIR / "kmeans.joblib")

# Load the preprocessor used during model training.
# It applies the same scaling and encoding to new bookings.
preprocessor = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")

# Load the saved feature configuration.
# It contains the features and the value used to fill missing Children.
feature_config = joblib.load(ARTIFACT_DIR / "feature_config.joblib")


# Get the default value used for missing Children.
CHILDREN_MODE = feature_config["children_mode"]

# Get the numerical features in their original training order.
NUM_FEATURES = feature_config["numerical_features"]

# Get the categorical features in their original training order.
CAT_FEATURES = feature_config["categorical_features"]


# Give each cluster a descriptive name based on its main characteristics.
SEGMENT_NAMES = {
    0: "Mostly Online TA - BB - Room D",
    1: "Mostly Online TA - BB - Room A",
    2: "Mostly Offline TA/TO - BB",
    3: "Mostly Online TA - SC",
    4: "Mostly Direct - BB",
    5: "Mostly Offline TA/TO - Transient-Party",
    6: "Mostly Family Bookings - Online TA - BB"
}


# Assign a new booking to one of the existing clusters.
def assign_cluster(booking):

    # Get Children from the booking.
    # If it is missing, use the mode calculated during training.
    children = booking.get("Children", CHILDREN_MODE)

    if pd.isna(children):
        children = CHILDREN_MODE

    # Get Babies from the booking.
    # If it is missing, use zero.
    babies = booking.get("Babies", 0)

    if pd.isna(babies):
        babies = 0

    # Calculate the two engineered features used during training.
    total_kids = children + babies
    total_nights = (
        booking["StaysInWeekNights"]
        + booking["StaysInWeekendNights"]
    )

    # Select the same eight features used to train K-Means.
    features = {
        "LeadTime": booking["LeadTime"],
        "Adults": booking["Adults"],
        "TotalKids": total_kids,
        "TotalNights": total_nights,
        "MarketSegment": booking["MarketSegment"],
        "CustomerType": booking["CustomerType"],
        "Meal": booking["Meal"],
        "ReservedRoomType": booking["ReservedRoomType"]
    }

    # Convert the booking features into a DataFrame.
    # The column order must match the training order.
    data = pd.DataFrame(
        [features],
        columns=NUM_FEATURES + CAT_FEATURES
    )

    # Apply the same preprocessing used during model training.
    # Transform is used because the preprocessor is already fitted.
    transformed_data = preprocessor.transform(data)

    # Predict the cluster number for this booking.
    segment = int(kmeans.predict(transformed_data)[0])

    # Return the cluster number and its descriptive name.
    return {
        "segment": segment,
        "segment_name": SEGMENT_NAMES.get(segment, f"Segment {segment}")
    }
