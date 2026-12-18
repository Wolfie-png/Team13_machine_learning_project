
from pathlib import Path
import pandas as pd


# ============================================================
# 1. LOAD DATASET
# ============================================================

dataset_path = Path(__file__).with_name("dataset.csv.xlsx")
df = pd.read_excel(dataset_path)
original_shape = df.shape

print("--- ORIGINAL DATASET ---")
print("Original shape:", original_shape)


# ============================================================
# 2. NORMALIZE TEXT AND MISSING VALUES
# ============================================================

# Remove leading and trailing spaces from text columns
# text_cols holds the names of all columns with string-like data types.
text_cols = df.select_dtypes(
    include=["object", "str", "string"]
).columns

for col in text_cols:
    df[col] = df[col].astype("string").str.strip()

# Convert different missing-value representations into pd.NA
missing_values = [
    "NULL", "null", "None", "NAN", "nan", ""
]

df = df.replace(missing_values, pd.NA)

print("\n--- MISSING VALUES AFTER NORMALIZATION ---")

missing = df.isna().sum().sort_values(ascending=False)
print(missing[missing > 0])

print("Total missing cells:", int(df.isna().sum().sum()))


# ============================================================
# 3. INVESTIGATE DUPLICATES (DO NOT REMOVE THEM)
# ============================================================

print("\n--- DUPLICATE INVESTIGATION ---")

duplicate_count = int(df.duplicated().sum())

print("Exact duplicate occurrences:", duplicate_count)

# Count all rows that belong to duplicate groups
duplicate_rows = df[df.duplicated(keep=False)]

print("Rows involved in duplicate groups:", len(duplicate_rows))

# Check duplicates after excluding Company
# This is for investigation only. It does not modify df.
if "Company" in df.columns:

    df_without_company = df.drop(columns=["Company"])

    duplicates_without_company = int(
        df_without_company.duplicated().sum()
    )

    duplicate_groups_without_company = df_without_company[
        df_without_company.duplicated(keep=False)
    ]

    print(
        "Duplicate occurrences without Company:",
        duplicates_without_company
    )

    print(
        "Rows involved in duplicate groups without Company:",
        len(duplicate_groups_without_company)
    )

print("No rows have been removed because of duplication.")


# ============================================================
# 4. DROP COMPANY
# ============================================================

if "Company" in df.columns:

    company_missing_pct = df["Company"].isna().mean() * 100

    print("\n--- COMPANY INVESTIGATION ---")
    print(
        "Company missing percentage:",
        round(company_missing_pct, 2), "%"
    )

    # Drop Company due to excessive missingness
    df = df.drop(columns=["Company"])

print("Shape after dropping Company:", df.shape)


# ============================================================
# 5. INSPECT REMAINING MISSING VALUES
# ============================================================

print("\n--- REMAINING MISSING VALUES ---")

missing = df.isna().sum().sort_values(ascending=False)
print(missing[missing > 0])

print(
    "Total remaining missing cells:",
    int(df.isna().sum().sum())
)

# Specifically inspect Children
print("\nMissing Children values:", int(df["Children"].isna().sum()))


# ============================================================
# 6. CHECK ADR (REGRESSION TARGET)
# ============================================================

print("\n--- ADR INVESTIGATION ---")

print(df["ADR"].describe())

print("Missing ADR:", int(df["ADR"].isna().sum()))
print("Negative ADR:", int((df["ADR"] < 0).sum()))
print("Zero ADR:", int((df["ADR"] == 0).sum()))

# Rows with missing target cannot be used for supervised regression
missing_target = int(df["ADR"].isna().sum())

if missing_target > 0:
    print(
        "\nRemoving rows with missing ADR because "
        "their target value is unknown."
    )
    df = df.dropna(subset=["ADR"])

# Do NOT automatically remove zero ADR or high ADR values.
# They require investigation, not automatic deletion.


# ============================================================
# 7. FINAL CLEANING SUMMARY
# ============================================================

print("\n--- FINAL CLEANING SUMMARY ---")

print("Original shape:", original_shape)
print("Final shape:", df.shape)

print(
    "Rows removed due to missing ADR:",
    missing_target
)

print(
    "Rows retained duplicate occurrences:",
    int(df.duplicated().sum())
)

print("Columns removed:", original_shape[1] - df.shape[1])
print("Remaining missing cells:", int(df.isna().sum().sum()))

print("\nColumns with missing values:")
print(df.isna().sum()[df.isna().sum() > 0])


# ============================================================
# 8. SAVE CLEANED DATASET
# ============================================================

output_path = "dataset_cleaned1.csv"

df.to_csv(output_path, index=False)

print(f"\nSaved cleaned dataset to {output_path}")
