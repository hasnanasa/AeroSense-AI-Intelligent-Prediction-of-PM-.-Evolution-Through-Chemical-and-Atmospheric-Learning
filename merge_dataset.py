
import pandas as pd

# ==========================================
# 1. LOAD DATASETS
# ==========================================

pollution = pd.read_csv("Casablanca_Pollution_2025.csv")

atmospheric = pd.read_csv(
    "ancient_Casablanca_ERA5_Atmospheric_2020_2025_CLEANED.csv"
)

# ==========================================
# 2. STANDARDIZE TIMESTAMPS
# ==========================================

pollution["timestamp"] = pd.to_datetime(
    pollution["timestamp"]
)

atmospheric["timestamp"] = pd.to_datetime(
    atmospheric["timestamp"]
)

# ==========================================
# 3. CHECK DUPLICATE TIMESTAMPS
# ==========================================

print("Pollution duplicates:",
      pollution["timestamp"].duplicated().sum())

print("Atmospheric duplicates:",
      atmospheric["timestamp"].duplicated().sum())

# ==========================================
# 4. MERGE DATASETS
# ==========================================

merged = pd.merge(
    pollution,
    atmospheric,
    on="timestamp",
    how="left",
    validate="one_to_one",
    indicator=True
)

# ==========================================
# 5. VERIFY TIMESTAMP MATCHING
# ==========================================

print("\nMerge results:")
print(merged["_merge"].value_counts())

# Check for unmatched pollution timestamps
unmatched = merged[merged["_merge"] != "both"]

print("\nUnmatched timestamps:", len(unmatched))

# ==========================================
# 6. REMOVE TEMPORARY MERGE COLUMN
# ==========================================

merged = merged.drop(columns=["_merge"])

# ==========================================
# 7. VALIDATE FINAL DATASET
# ==========================================

print("\nFinal dataset shape:", merged.shape)

print("\nColumns:")
print(merged.columns.tolist())

print("\nDuplicate timestamps:",
      merged["timestamp"].duplicated().sum())

print("\nMissing values:")
print(merged.isna().sum())

print("\nDate range:")
print(
    merged["timestamp"].min(),
    "to",
    merged["timestamp"].max()
)

# ==========================================
# 8. SAVE FINAL DATASET
# ==========================================

output_file = "Casablanca_PM25_Complete_Dataset.csv"

merged.to_csv(output_file, index=False)

print("\nFinal dataset saved successfully:")
print(output_file)

