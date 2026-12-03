
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_FILE = "Casablanca_PM25_Complete_Dataset.csv"

OUTPUT_DIR = "PM25_EVOLUTION_ANALYSIS"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

TIME_COL = "timestamp"
PM_COL = "PM25_RH35_GCC"
WIND_COL = "wind_speed"

COMPONENTS = [
    "NO", "NO2", "SO2", "NH3", "O3", "H2O2",
    "HNO3", "N2O5", "ISOP", "BENZ", "TOLU",
    "XYLE", "ALK4", "C2H6", "C3H8", "BCPI",
    "BCPO", "DST1", "DST2", "DST3", "DST4",
    "SALA", "SALC"
]

TRAIN_RATIO = 0.80
RANDOM_STATE = 42

os.makedirs(PLOTS_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

required = [TIME_COL, PM_COL, WIND_COL] + COMPONENTS
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")

for col in [PM_COL, WIND_COL] + COMPONENTS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = (
    df.dropna(subset=[TIME_COL])
      .sort_values(TIME_COL)
      .drop_duplicates(subset=[TIME_COL])
      .reset_index(drop=True)
)

# Invalid or negative concentrations are treated as missing.
for col in [PM_COL] + COMPONENTS:
    df.loc[(df[col] < 0) | (~np.isfinite(df[col])), col] = np.nan

df.loc[
    (~np.isfinite(df[WIND_COL])) | (df[WIND_COL] < 0),
    WIND_COL
] = np.nan

print(f"Observations: {len(df):,}")
print(f"Period: {df[TIME_COL].min()} to {df[TIME_COL].max()}")

# ============================================================
# 3. BUILD THE FUTURE PM2.5 TARGET
# ============================================================

# We require consecutive hourly observations.
previous_is_one_hour = (
    df[TIME_COL].diff() == pd.Timedelta(hours=1)
)

next_is_one_hour = (
    df[TIME_COL].shift(-1) - df[TIME_COL]
    == pd.Timedelta(hours=1)
)

# Target: PM2.5 change during the NEXT hour.
future_pm_change = df[PM_COL].shift(-1) - df[PM_COL]

future_pm_change.loc[~next_is_one_hour] = np.nan

# Historical PM2.5 change during the PREVIOUS hour.
historical_pm_change = df[PM_COL] - df[PM_COL].shift(1)

historical_pm_change.loc[~previous_is_one_hour] = np.nan

# ============================================================
# 4. BUILD PREDICTOR VARIABLES AT TIME t
# ============================================================

features = pd.DataFrame(index=df.index)

# A. Current chemical state: X_i(t)
for component in COMPONENTS:
    features[f"{component}_current"] = df[component]

# B. Chemical evolution: X_i(t) - X_i(t-1)
for component in COMPONENTS:
    change = df[component] - df[component].shift(1)
    change.loc[~previous_is_one_hour] = np.nan

    features[f"{component}_change_1h"] = change

# C. Current atmospheric condition
features["wind_speed_current"] = df[WIND_COL]

# D. Current PM2.5 state and its recent evolution
features["PM25_current"] = df[PM_COL]
features["PM25_previous_change_1h"] = historical_pm_change

# Target
features["future_PM25_change_1h"] = future_pm_change

features[TIME_COL] = df[TIME_COL]

# Remove rows where the future target is unavailable.
analysis = features.dropna(
    subset=["future_PM25_change_1h"]
).reset_index(drop=True)

print(f"\nValid prediction samples: {len(analysis):,}")

# ============================================================
# 5. CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================

# Split by time, never randomly.
split_index = int(len(df) * TRAIN_RATIO)
split_time = df.loc[split_index, TIME_COL]

train = analysis[analysis[TIME_COL] < split_time].copy()
test = analysis[analysis[TIME_COL] >= split_time].copy()

print("\nChronological split:")
print(f"Training: {len(train):,}")
print(f"Testing:  {len(test):,}")
print(f"Split timestamp: {split_time}")

# ============================================================
# 6. ANALYZE EACH FEATURE AGAINST FUTURE PM2.5 CHANGE
# ============================================================

feature_names = [
    col for col in features.columns
    if col not in [TIME_COL, "future_PM25_change_1h"]
]

results = []

def calculate_metrics(data, feature):
    pair = data[[feature, "future_PM25_change_1h"]].dropna()

    if len(pair) < 100:
        return None

    x = pair[feature].values
    y = pair["future_PM25_change_1h"].values

    if np.std(x) == 0 or np.std(y) == 0:
        return None

    pearson_r = pearsonr(x, y)[0]
    spearman_r = spearmanr(x, y)[0]

    mi = mutual_info_regression(
        x.reshape(-1, 1),
        y,
        random_state=RANDOM_STATE
    )[0]

    return {
        "Observations": len(pair),
        "Pearson": pearson_r,
        "Spearman": spearman_r,
        "Mutual_Information": mi
    }


for feature in feature_names:

    train_metrics = calculate_metrics(train, feature)
    test_metrics = calculate_metrics(test, feature)

    if train_metrics is None or test_metrics is None:
        print(f"Skipping {feature}: insufficient variation/data")
        continue

    results.append({
        "Feature": feature,
        "Train_Observations": train_metrics["Observations"],
        "Train_Pearson": train_metrics["Pearson"],
        "Train_Spearman": train_metrics["Spearman"],
        "Train_MI": train_metrics["Mutual_Information"],
        "Test_Observations": test_metrics["Observations"],
        "Test_Pearson": test_metrics["Pearson"],
        "Test_Spearman": test_metrics["Spearman"],
        "Test_MI": test_metrics["Mutual_Information"]
    })

results_df = pd.DataFrame(results)

# ============================================================
# 7. GROUP FEATURES
# ============================================================

def identify_group(feature):

    if feature.endswith("_current") and feature in [
        f"{c}_current" for c in COMPONENTS
    ]:
        return "Chemical current state"

    if feature.endswith("_change_1h"):
        if feature.startswith("PM25_"):
            return "Historical PM2.5 evolution"
        return "Chemical evolution"

    if feature == "wind_speed_current":
        return "Atmospheric influence"

    if feature == "PM25_current":
        return "Current PM2.5 state"

    return "Other"


results_df["Feature_Group"] = results_df["Feature"].apply(
    identify_group
)

results_df["Test_Direction"] = np.select(
    [
        results_df["Test_Spearman"] > 0,
        results_df["Test_Spearman"] < 0
    ],
    [
        "Positive",
        "Negative"
    ],
    default="No monotonic direction"
)

# Rank features using training MI.
# Test metrics are reserved for checking whether associations persist.
results_df = results_df.sort_values(
    "Train_MI",
    ascending=False
)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "future_PM25_relationships.csv"),
    index=False
)

# ============================================================
# 8. ANALYZE FUTURE PM2.5 CHANGE DISTRIBUTION
# ============================================================

target = analysis["future_PM25_change_1h"]

stable_threshold = 0.5

direction = np.where(
    target > stable_threshold,
    "Increase",
    np.where(
        target < -stable_threshold,
        "Decrease",
        "Stable"
    )
)

direction_counts = pd.Series(direction).value_counts()

direction_counts.to_csv(
    os.path.join(OUTPUT_DIR, "future_PM25_direction_counts.csv"),
    header=["Count"]
)

print("\nFuture PM2.5 change distribution:")
print(direction_counts)

print("\nTarget statistics:")
print(target.describe())

# ============================================================
# 9. VISUALIZE THE MOST INFORMATIVE FEATURES
# ============================================================

top_features = results_df.head(10)["Feature"].tolist()

for feature in top_features:

    pair = train[[feature, "future_PM25_change_1h"]].dropna()

    if len(pair) < 100:
        continue

    # Quantile-based bins help visualize the average response.
    pair = pair.copy()

    try:
        pair["Wind_or_feature_bin"] = pd.qcut(
            pair[feature],
            q=20,
            duplicates="drop"
        )

        grouped = pair.groupby(
            "Wind_or_feature_bin",
            observed=True
        ).agg(
            feature_mean=(feature, "mean"),
            future_change_mean=("future_PM25_change_1h", "mean"),
            sample_count=("future_PM25_change_1h", "size")
        ).reset_index(drop=True)

        plt.figure(figsize=(8, 5))

        plt.plot(
            grouped["feature_mean"],
            grouped["future_change_mean"],
            marker="o"
        )

        plt.axhline(0, linestyle="--")

        plt.xlabel(feature)
        plt.ylabel("Mean future PM2.5 change (+1h)")
        plt.title(f"{feature} vs future PM2.5 evolution")

        plt.grid(alpha=0.2)
        plt.tight_layout()

        safe_name = feature.replace("/", "_")

        plt.savefig(
            os.path.join(PLOTS_DIR, f"{safe_name}.png"),
            dpi=200
        )

        plt.close()

    except ValueError:
        continue

# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("PM2.5 FUTURE EVOLUTION ANALYSIS")
print("=" * 75)

print(
    results_df[
        [
            "Feature",
            "Feature_Group",
            "Train_Spearman",
            "Test_Spearman",
            "Train_MI",
            "Test_MI",
            "Test_Direction"
        ]
    ].to_string(index=False)
)

print("\nAnalysis completed.")
print(f"Results folder: {OUTPUT_DIR}")
print(f"Plots folder: {PLOTS_DIR}")
