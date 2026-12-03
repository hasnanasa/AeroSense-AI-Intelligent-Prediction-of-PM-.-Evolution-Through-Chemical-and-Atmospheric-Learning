
import pandas as pd
import numpy as np

# 1. Load the existing ERA5 dataset
df = pd.read_csv("Casablanca_ERA5_Atmospheric_2020_2025.csv")

# 2. Convert numerical columns to numeric types
columns = ["wind_speed", "rainfall", "solar_radiation"]

for col in columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 3. Correct numerical precision artifacts
# Rainfall is physically non-negative.
# Remove only tiny negative values caused by floating-point precision.
rainfall_tolerance = 1e-5  # mm

df.loc[
    df["rainfall"].between(-rainfall_tolerance, 0),
    "rainfall"
] = 0

# Solar radiation is physically non-negative.
# Remove only tiny values around zero, including negative artifacts.
solar_tolerance = 0.001  # W/m²

df.loc[
    df["solar_radiation"].abs() < solar_tolerance,
    "solar_radiation"
] = 0

# 4. Validate the corrections
print("Negative rainfall values:", (df["rainfall"] < 0).sum())
print("Negative solar radiation values:",
      (df["solar_radiation"] < 0).sum())

print("\nFirst observations:")
print(df.head(10))

# 5. Save the cleaned dataset
df.to_csv(
    "Casablanca_ERA5_Atmospheric_2020_2025_CLEANED.csv",
    index=False
)

print("\nCleaned dataset saved successfully.")
