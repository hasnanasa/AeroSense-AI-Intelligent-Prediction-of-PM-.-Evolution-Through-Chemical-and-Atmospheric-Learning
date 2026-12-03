
import os
import numpy as np
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

FILE_PATH = "Casablanca_PM25_Complete_Dataset.csv"
TARGET = "PM25_RH35_GCC"

COMPONENTS = [
    "NO", "NO2", "SO2", "NH3", "O3", "H2O2",
    "HNO3", "N2O5", "ISOP", "BENZ", "TOLU",
    "XYLE", "ALK4", "C2H6", "C3H8", "BCPI",
    "BCPO", "DST1", "DST2", "DST3", "DST4",
    "SALA", "SALC"
]

OUTPUT_DIR = "COMPONENT_VARIANCE_CORRELATION"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(FILE_PATH)

columns = COMPONENTS + [TARGET]

for col in columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

data = df[columns].replace([np.inf, -np.inf], np.nan)

print("Dataset shape:", data.shape)
print("Missing values:")
print(data.isna().sum())

# ==========================================
# 3. DESCRIPTIVE STATISTICS
# ==========================================

stats = data[COMPONENTS].describe().T

stats["variance"] = data[COMPONENTS].var()
stats["standard_deviation"] = data[COMPONENTS].std()
stats["coefficient_of_variation"] = (
    stats["standard_deviation"] / stats["mean"].abs()
)

stats = stats.reset_index()
stats = stats.rename(columns={"index": "component"})

stats.to_csv(
    os.path.join(OUTPUT_DIR, "component_variance_statistics.csv"),
    index=False
)

print("\n========== COMPONENT VARIANCE ==========")
print(
    stats[
        ["component", "mean", "variance",
         "standard_deviation", "coefficient_of_variation"]
    ].to_string(index=False)
)

# ==========================================
# 4. PEARSON CORRELATION MATRIX
# ==========================================

pearson = data[COMPONENTS].corr(method="pearson")

pearson.to_csv(
    os.path.join(OUTPUT_DIR, "pearson_component_matrix.csv")
)

# ==========================================
# 5. SPEARMAN CORRELATION MATRIX
# ==========================================

spearman = data[COMPONENTS].corr(method="spearman")

spearman.to_csv(
    os.path.join(OUTPUT_DIR, "spearman_component_matrix.csv")
)

# ==========================================
# 6. COMPONENT–PM2.5 CORRELATIONS
# ==========================================

pearson_pm25 = data[COMPONENTS + [TARGET]].corr(
    method="pearson"
)[TARGET].drop(TARGET)

spearman_pm25 = data[COMPONENTS + [TARGET]].corr(
    method="spearman"
)[TARGET].drop(TARGET)

pm25_results = pd.DataFrame({
    "component": COMPONENTS,
    "pearson_PM25": pearson_pm25.reindex(COMPONENTS).values,
    "spearman_PM25": spearman_pm25.reindex(COMPONENTS).values
})

pm25_results.to_csv(
    os.path.join(OUTPUT_DIR, "component_PM25_correlations.csv"),
    index=False
)

# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n========== PEARSON MATRIX ==========")
print(pearson.round(3).to_string())

print("\n========== SPEARMAN MATRIX ==========")
print(spearman.round(3).to_string())

print("\n========== COMPONENT–PM2.5 ==========")
print(pm25_results.to_string(index=False))

print("\nResults saved in:", OUTPUT_DIR)
