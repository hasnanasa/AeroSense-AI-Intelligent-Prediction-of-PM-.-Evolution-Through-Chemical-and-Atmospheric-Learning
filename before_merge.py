
import pandas as pd

df = pd.read_csv(
    "Casablanca_ERA5_Atmospheric_2020_2025_CLEANED.csv"
)

# Find rows with missing atmospheric values
missing = df[
    df[["rainfall", "solar_radiation"]].isna().any(axis=1)
]

print("Missing observations:", len(missing))

print("\nMissing values by column:")
print(missing.isna().sum())

print("\nMissing observations:")
print(missing.to_string(index=False))

# Check whether both variables are missing at the same timestamps
print(
    "\nBoth missing simultaneously:",
    (
        df["rainfall"].isna() &
        df["solar_radiation"].isna()
    ).sum()
)
