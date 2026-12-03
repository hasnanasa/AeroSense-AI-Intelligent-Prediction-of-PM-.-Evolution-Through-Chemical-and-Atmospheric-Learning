
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import pdist, squareform
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from pathlib import Path

# =====================================================
# CONFIGURATION
# =====================================================

FILE = "Casablanca_PM25_Complete_Dataset.csv"
OUTPUT = Path("PM25_RELATIONSHIPS")
OUTPUT.mkdir(exist_ok=True)

TARGET = "PM25_RH35_GCC"
TIME = "timestamp"

COMPONENTS = [
    "NO", "NO2", "SO2", "NH3", "O3", "H2O2", "HNO3",
    "N2O5", "ISOP", "BENZ", "TOLU", "XYLE", "ALK4",
    "C2H6", "C3H8", "BCPI", "BCPO",
    "DST1", "DST2", "DST3", "DST4", "SALA", "SALC"
]

ATMOSPHERIC = [
    "wind_speed", "rainfall", "solar_radiation"
]

VARIABLES = COMPONENTS + ATMOSPHERIC

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(FILE)
df[TIME] = pd.to_datetime(df[TIME])
df = df.sort_values(TIME).reset_index(drop=True)

for col in [TARGET] + VARIABLES:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Keep rows where PM2.5 was actually measured.
df = df.dropna(subset=[TARGET]).copy()

# Do not replace missing predictor measurements with zero.
# Actual zero concentrations remain zero.

print("Dataset shape:", df.shape)
print("Period:", df[TIME].min(), "to", df[TIME].max())

# =====================================================
# DISTANCE CORRELATION
# =====================================================

def distance_correlation(x, y):
    x = np.asarray(x).reshape(-1, 1)
    y = np.asarray(y).reshape(-1, 1)

    a = squareform(pdist(x))
    b = squareform(pdist(y))

    A = a - a.mean(axis=0) - a.mean(axis=1)[:, None] + a.mean()
    B = b - b.mean(axis=0) - b.mean(axis=1)[:, None] + b.mean()

    dcov2 = np.mean(A * B)
    dvar_x = np.mean(A * A)
    dvar_y = np.mean(B * B)

    denominator = np.sqrt(dvar_x * dvar_y)

    if denominator == 0:
        return np.nan

    return np.sqrt(max(dcov2, 0) / denominator)

# =====================================================
# LINEAR + NONLINEAR RELATIONSHIPS
# =====================================================


# =====================================================
# LINEAR + NONLINEAR RELATIONSHIPS
# =====================================================

results = []

for variable in VARIABLES:

    data = df[[variable, TARGET]].dropna()

    x = data[variable].values
    y = data[TARGET].values

    if len(data) < 30 or np.std(x) == 0 or np.std(y) == 0:
        continue

    pearson_r, pearson_p = pearsonr(x, y)
    spearman_r, spearman_p = spearmanr(x, y)

    # Mutual information
    mi = mutual_info_regression(
        x.reshape(-1, 1),
        y,
        random_state=42,
        n_neighbors=5
    )[0]

    results.append({
        "Variable": variable,
        "N": len(data),
        "Pearson_r": pearson_r,
        "Pearson_p": pearson_p,
        "Spearman_r": spearman_r,
        "Spearman_p": spearman_p,
        "Mutual_Information": mi
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "linear_nonlinear_relationships.csv",
    index=False
)

print("\nRELATIONSHIP RESULTS")
print(results_df.to_string(index=False))


# =====================================================
# TIME-LAGGED PEARSON AND SPEARMAN CORRELATIONS
# Positive lag: component precedes PM2.5.
# =====================================================

MAX_LAG = 24
lag_results = []

for variable in VARIABLES:

    for lag in range(-MAX_LAG, MAX_LAG + 1):

        if lag > 0:
            x = df[variable].shift(lag)
            y = df[TARGET]

        elif lag < 0:
            x = df[variable]
            y = df[TARGET].shift(-lag)

        else:
            x = df[variable]
            y = df[TARGET]

        valid = pd.concat([x, y], axis=1).dropna()

        if len(valid) < 30:
            continue

        xv = valid.iloc[:, 0].values
        yv = valid.iloc[:, 1].values

        if np.std(xv) == 0 or np.std(yv) == 0:
            continue

        pr = pearsonr(xv, yv)[0]
        sr = spearmanr(xv, yv)[0]

        lag_results.append({
            "Variable": variable,
            "Lag_hours": lag,
            "N": len(valid),
            "Pearson_r": pr,
            "Spearman_r": sr
        })

lag_df = pd.DataFrame(lag_results)

lag_df.to_csv(
    OUTPUT / "time_lagged_relationships.csv",
    index=False
)

# =====================================================
# TEMPORAL EVOLUTION: YEARLY RELATIONSHIPS
# =====================================================

df["Year"] = df[TIME].dt.year

yearly_results = []

for year, group in df.groupby("Year"):

    for variable in VARIABLES:

        data = group[[variable, TARGET]].dropna()

        if len(data) < 30:
            continue

        x = data[variable].values
        y = data[TARGET].values

        if np.std(x) == 0 or np.std(y) == 0:
            continue

        yearly_results.append({
            "Year": year,
            "Variable": variable,
            "N": len(data),
            "Pearson_r": pearsonr(x, y)[0],
            "Spearman_r": spearmanr(x, y)[0]
        })

pd.DataFrame(yearly_results).to_csv(
    OUTPUT / "yearly_relationships.csv",
    index=False
)

print("\nAnalysis completed.")
print("Results saved in:", OUTPUT.resolve())
