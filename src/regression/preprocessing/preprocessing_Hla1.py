# 1. Prepare and split the dataset into training and testing sets.
# 2. Define a reusable preprocessing pipeline that later models will fit.

import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. FEATURE PREPARATION FUNCTION
# ============================================================

def prepare_features(data):
# copy the data to avoid modifying the original DataFrame 
    data = data.copy()

    # Agent is an identifier, not a numerical measurement.
    # Convert its IDs into categorical strings.
    agent_values = pd.to_numeric(
        data["Agent"], errors="coerce"
    )

    data["Agent"] = agent_values.map(
        lambda value: str(int(value))
        if pd.notna(value) else np.nan
    )
# feature engineering: create a new feature TotalNights by summing StaysInWeekendNights and StaysInWeekNights
    # Add TotalNights if it has not already been created.
    if "TotalNights" not in data.columns:
        data["TotalNights"] = (
            data["StaysInWeekendNights"]
            + data["StaysInWeekNights"]
        )

    # Convert text columns to ordinary object columns
    # and represent missing values as np.nan.
    categorical_columns = data.select_dtypes(
        include=["object", "string"]
    ).columns

    for col in categorical_columns:
        data[col] = data[col].astype(object)
        data[col] = data[col].where(
            pd.notna(data[col]), np.nan
        )

    return data


# ============================================================
# 2. REUSABLE PREPROCESSING PIPELINE FUNCTION
# ============================================================


# ============================HLA'S CHANGE==================================================
# scale_numeric=False is used for tree models (XGBoost)
def create_preprocessor(X_train, scale_numeric=True):

    # Agent must be categorical even if pandas reads
    # its numeric-looking IDs as numbers.
    X_train = X_train.copy()
    X_train["Agent"] = X_train["Agent"].astype(object)

    cat_cols = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    num_cols = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    children_cols = ["Children"]

    other_num_cols = [
        col for col in num_cols
        if col not in children_cols
    ]

    print("\n--- PREPROCESSING FEATURE TYPES ---")
    print("Categorical features:", cat_cols)
    print("Other numerical features:", other_num_cols)
    print("Children feature:", children_cols)

    # Numerical features:
    # Missing values -> median
    # Scaling -> StandardScaler
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)



    # Children:
    # Missing values -> most frequent value
    # Scaling -> StandardScaler
    children_steps = [("impute", SimpleImputer(strategy="most_frequent"))]
    if scale_numeric:
        children_steps.append(("scale", StandardScaler()))
    children_pipe = Pipeline(children_steps)
    

    # Categorical features:
    # Missing values -> "Missing"
    # Encoding -> One-Hot Encoding
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(
            strategy="constant",
            fill_value="Missing"
        )),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=20
        ))
    ])

    # Combine all preprocessing operations.
    preprocess = ColumnTransformer([
        ("num", numeric_pipe, other_num_cols),
        ("children", children_pipe, children_cols),
        ("cat", categorical_pipe, cat_cols)
    ])

    return preprocess


# ============================================================
# 3. MAIN DATA PREPARATION FUNCTION
# ============================================================

def main():

    # --------------------------------------------------------
    # LOAD CLEANED DATASET
    # --------------------------------------------------------

    df = pd.read_csv("dataset_cleaned1.csv")
    # Regression only: remove the single implausible booking (ADR = 5400)
    df = df[df["ADR"] <= 1000].reset_index(drop=True)
    print("--- DATASET ---")
    print("Loaded shape:", df.shape)
    print("Exact duplicate occurrences:", int(df.duplicated().sum()))
    print("Missing ADR:", int(df["ADR"].isna().sum()))
    print("Zero ADR:", int((df["ADR"] == 0).sum()))

    # --------------------------------------------------------
    # DEFINE TARGET AND REMOVE LEAKAGE-PRONE FEATURES
    # --------------------------------------------------------

    # Prediction point: when the booking is initially created.
    y = df["ADR"]

    post_booking_cols = [
        "IsCanceled",
        "ReservationStatus",
        "ReservationStatusDate",
        "AssignedRoomType",
        "BookingChanges",
        "DaysInWaitingList"
    ]

    X = df.drop(columns=["ADR"] + post_booking_cols)

    print("\n--- FEATURE SELECTION ---")
    print("Target: ADR")
    print("Removed columns:", post_booking_cols)
    print("Initial feature count:", X.shape[1])

    # --------------------------------------------------------
    # FEATURE ENGINEERING AND DATA TYPE PREPARATION
    # --------------------------------------------------------

    X = prepare_features(X)

    print("\nFeatures after preparation:", X.shape[1])

    # --------------------------------------------------------
    # GROUPED TRAIN/TEST SPLIT
    # --------------------------------------------------------

    # Identical feature profiles are assigned to the same group.
    groups = pd.util.hash_pandas_object(
        X, index=False
    ).astype("uint64")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_indices].copy()
    X_test = X.iloc[test_indices].copy()

    y_train = y.iloc[train_indices].copy()
    y_test = y.iloc[test_indices].copy()

    groups_train = groups.iloc[train_indices].copy()

    print("\n--- TRAIN/TEST SPLIT ---")
    print("Train:", X_train.shape, y_train.shape)
    print("Test:", X_test.shape, y_test.shape)

    print(
        "Actual training percentage:",
        round(len(X_train) / len(X) * 100, 2), "%"
    )

    print(
        "Actual testing percentage:",
        round(len(X_test) / len(X) * 100, 2), "%"
    )

    # --------------------------------------------------------
    # DISPLAY FEATURE TYPES
    # --------------------------------------------------------

    cat_cols = X_train.select_dtypes(
        exclude="number"
    ).columns.tolist()

    num_cols = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    print("\n--- FEATURE TYPES ---")
    print("Categorical columns:", len(cat_cols), cat_cols)
    print("Numerical columns:", len(num_cols), num_cols)

    # --------------------------------------------------------
    # SAVE TRAINING AND TESTING DATA
    # --------------------------------------------------------

    # These are raw feature partitions.
    # The preprocessing pipeline is fitted later inside
    # each model's pipeline during cross-validation.

    X_train.to_csv("X_train.csv", index=False)
    X_test.to_csv("X_test.csv", index=False)

    y_train.to_csv("y_train.csv", index=False)
    y_test.to_csv("y_test.csv", index=False)

    groups_train.to_csv("groups_train.csv", index=False)

    print("\n--- SAVED FILES ---")
    print("X_train.csv")
    print("X_test.csv")
    print("y_train.csv")
    print("y_test.csv")
    print("groups_train.csv")

    print("\nData preparation completed successfully.")
    print("The preprocessing pipeline has NOT been fitted.")


# ============================================================
# 4. RUN MAIN ONLY WHEN THIS FILE IS EXECUTED DIRECTLY
# ============================================================

if __name__ == "__main__":
    main()
