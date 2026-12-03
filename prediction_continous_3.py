
# ================================================================
# POLLUTION-CONDITION ROBUSTNESS
#
# Missing numerical values: replaced with 0
# No model retraining.
# Uses existing Ridge and HGB predictions.
# ================================================================

import os
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

warnings.filterwarnings("ignore")


# ================================================================
# CONFIGURATION
# ================================================================

DATASET_PATH = "Casablanca_PM25_Complete_Dataset.csv"

PREDICTIONS_PATH = os.path.join(
    "pm25_prediction_results",
    "prediction_results.csv"
)

OUTPUT_PATH = os.path.join(
    "pm25_prediction_results",
    "pollution_condition_robustness_results.csv"
)

TIMESTAMP_COL = "timestamp"
PM25_COL = "PM25_RH35_GCC"

TEST_RATIO = 0.20

MODELS = {
    "Ridge": "Ridge_predicted_delta",
    "HGB": "HGB_predicted_delta",
}

ACTUAL_COL = "actual_delta"
CURRENT_PM25_COL = "observed_PM25"

CONDITION_NAMES = [
    "Low",
    "Moderate",
    "High",
    "Very high"
]


# ================================================================
# 1. DIRECTION CLASSIFICATION
# ================================================================

def classify_direction(values):

    return np.where(
        np.asarray(values) > 0,
        "Increase",
        "Decrease"
    )


# ================================================================
# 2. METRIC CALCULATION
# ================================================================

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = (
        r2_score(actual, predicted)
        if len(actual) >= 2
        and np.unique(actual).size >= 2
        else np.nan
    )

    actual_direction = classify_direction(actual)

    predicted_direction = classify_direction(predicted)

    accuracy = accuracy_score(
        actual_direction,
        predicted_direction
    )

    balanced_accuracy = balanced_accuracy_score(
        actual_direction,
        predicted_direction
    )

    macro_f1 = f1_score(
        actual_direction,
        predicted_direction,
        labels=["Decrease", "Increase"],
        average="macro",
        zero_division=0
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Direction_accuracy": accuracy,
        "Balanced_accuracy": balanced_accuracy,
        "Macro_F1": macro_f1,
        "Exact_zero_predictions": int(
            np.sum(predicted == 0)
        ),
    }


# ================================================================
# 3. LOAD RAW DATASET
# ================================================================

print("\n" + "=" * 75)
print("POLLUTION-CONDITION ROBUSTNESS EXPERIMENT")
print("=" * 75)

print("\nLoading raw atmospheric dataset...")

df = pd.read_csv(DATASET_PATH)

df[TIMESTAMP_COL] = pd.to_datetime(
    df[TIMESTAMP_COL],
    errors="coerce"
)

df[PM25_COL] = pd.to_numeric(
    df[PM25_COL],
    errors="coerce"
)

# Replace infinite PM2.5 values with NaN.
df[PM25_COL] = df[PM25_COL].replace(
    [np.inf, -np.inf],
    np.nan
)

# Count missing PM2.5 values.
raw_missing_count = int(
    df[PM25_COL].isna().sum()
)

# Replace missing PM2.5 concentrations with zero.
df[PM25_COL] = df[PM25_COL].fillna(0)

print(
    "Missing PM2.5 values replaced with zero:",
    raw_missing_count
)

# Invalid timestamps cannot be used for chronological splitting.
invalid_timestamps = int(
    df[TIMESTAMP_COL].isna().sum()
)

if invalid_timestamps > 0:

    print(
        "Rows removed due to invalid timestamps:",
        invalid_timestamps
    )

df = (
    df.dropna(subset=[TIMESTAMP_COL])
      .sort_values(TIMESTAMP_COL)
      .reset_index(drop=True)
)

print(f"Raw observations: {len(df):,}")

# Same chronological 80/20 split used by prediction.py.
split_index = int(
    len(df) * (1 - TEST_RATIO)
)

train_df = df.iloc[:split_index].copy()

test_df = df.iloc[split_index:].copy()

print(
    f"Training observations: {len(train_df):,}"
)

print(
    f"Training start: {train_df[TIMESTAMP_COL].min()}"
)

print(
    f"Training end:   {train_df[TIMESTAMP_COL].max()}"
)

print(
    f"Test start:      {test_df[TIMESTAMP_COL].min()}"
)

print(
    f"Test end:        {test_df[TIMESTAMP_COL].max()}"
)


# ================================================================
# 4. TRAINING-ONLY CONCENTRATION QUARTILES
# ================================================================

training_pm25 = train_df[PM25_COL].to_numpy()

training_pm25 = training_pm25[
    np.isfinite(training_pm25) &
    (training_pm25 >= 0)
]

if len(training_pm25) == 0:
    raise ValueError(
        "No valid training PM2.5 concentrations found."
    )

q1, q2, q3 = np.quantile(
    training_pm25,
    [0.25, 0.50, 0.75]
)

print("\n" + "=" * 75)
print("TRAINING-ONLY PM2.5 CONCENTRATION THRESHOLDS")
print("=" * 75)

print(f"Q1 (25th percentile): {q1:.4f} µg/m³")
print(f"Q2 (50th percentile): {q2:.4f} µg/m³")
print(f"Q3 (75th percentile): {q3:.4f} µg/m³")

print("\nPollution-condition definitions:")

print(f"Low:       PM2.5 <= {q1:.4f}")

print(f"Moderate:  {q1:.4f} < PM2.5 <= {q2:.4f}")

print(f"High:      {q2:.4f} < PM2.5 <= {q3:.4f}")

print(f"Very high: PM2.5 > {q3:.4f}")


# ================================================================
# 5. LOAD EXISTING PREDICTIONS
# ================================================================

print("\nLoading existing prediction results...")

results = pd.read_csv(PREDICTIONS_PATH)

required_columns = [
    TIMESTAMP_COL,
    ACTUAL_COL,
    CURRENT_PM25_COL,
    *MODELS.values()
]

missing_columns = [
    col for col in required_columns
    if col not in results.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in prediction results: {missing_columns}"
    )

results[TIMESTAMP_COL] = pd.to_datetime(
    results[TIMESTAMP_COL],
    errors="coerce"
)

numeric_columns = [
    ACTUAL_COL,
    CURRENT_PM25_COL,
    *MODELS.values()
]

for col in numeric_columns:

    results[col] = pd.to_numeric(
        results[col],
        errors="coerce"
    )

# Replace positive and negative infinity with NaN.
results[numeric_columns] = results[numeric_columns].replace(
    [np.inf, -np.inf],
    np.nan
)

# Report missing numerical values before replacement.
print("\nMissing numerical values before replacement:")

missing_counts = results[numeric_columns].isna().sum()

print(missing_counts.to_string())

total_missing = int(
    missing_counts.sum()
)

# Replace ALL missing numerical values with zero.
results[numeric_columns] = results[numeric_columns].fillna(0)

print(
    "\nTotal numerical values replaced with zero:",
    total_missing
)

print("\nRemaining numerical NaNs:")

print(
    results[numeric_columns].isna().sum().to_string()
)

# Remove only rows with invalid timestamps.
invalid_prediction_timestamps = int(
    results[TIMESTAMP_COL].isna().sum()
)

if invalid_prediction_timestamps > 0:

    print(
        "\nRows removed due to invalid prediction timestamps:",
        invalid_prediction_timestamps
    )

results = (
    results.dropna(subset=[TIMESTAMP_COL])
           .sort_values(TIMESTAMP_COL)
           .reset_index(drop=True)
)

if results.empty:
    raise ValueError(
        "No valid prediction observations found."
    )

if results[TIMESTAMP_COL].duplicated().any():
    raise ValueError(
        "Duplicate timestamps detected in prediction results."
    )

# Current PM2.5 must be nonnegative.
# Negative values are invalid physical concentrations.
negative_pm25_count = int(
    (results[CURRENT_PM25_COL] < 0).sum()
)

if negative_pm25_count > 0:
    raise ValueError(
        f"Found {negative_pm25_count} negative current PM2.5 values."
    )

print(f"\nPrediction observations: {len(results):,}")

print(
    f"Prediction start: {results[TIMESTAMP_COL].min()}"
)

print(
    f"Prediction end:   {results[TIMESTAMP_COL].max()}"
)

actual_zero_count = int(
    (results[ACTUAL_COL] == 0).sum()
)

print(
    f"\nExact-zero actual variations: {actual_zero_count:,}"
)


# ================================================================
# 6. CHECK TEST PERIOD ALIGNMENT
# ================================================================

expected_test_start = test_df[TIMESTAMP_COL].min()

expected_test_end = test_df[TIMESTAMP_COL].max()

print("\n" + "=" * 75)
print("CHRONOLOGICAL TEST-PERIOD CHECK")
print("=" * 75)

print(f"Expected test start: {expected_test_start}")
print(f"Expected test end:   {expected_test_end}")

print(f"Prediction start:    {results[TIMESTAMP_COL].min()}")
print(f"Prediction end:      {results[TIMESTAMP_COL].max()}")

if (
    results[TIMESTAMP_COL].min() < expected_test_start
    or results[TIMESTAMP_COL].max() > expected_test_end
):
    raise ValueError(
        "Prediction timestamps do not match the expected "
        "chronological test period."
    )

print("Test-period boundaries: consistent.")


# ================================================================
# 7. ASSIGN POLLUTION CONDITIONS
# ================================================================

conditions = [
    results[CURRENT_PM25_COL] <= q1,

    (results[CURRENT_PM25_COL] > q1)
    & (results[CURRENT_PM25_COL] <= q2),

    (results[CURRENT_PM25_COL] > q2)
    & (results[CURRENT_PM25_COL] <= q3),

    results[CURRENT_PM25_COL] > q3,
]

results["Pollution_condition"] = np.select(
    conditions,
    CONDITION_NAMES,
    default="Unclassified"
)


# ================================================================
# 8. POLLUTION CONDITIONS IN TEST SET
# ================================================================

print("\n" + "=" * 75)
print("POLLUTION CONDITIONS IN THE TEST SET")
print("=" * 75)

for condition in CONDITION_NAMES:

    subset = results[
        results["Pollution_condition"] == condition
    ]

    if len(subset) == 0:

        print(f"\n{condition.upper()}: No observations")

        continue

    print(f"\n{condition.upper()} POLLUTION")

    print(f"Observations: {len(subset):,}")

    print(
        f"Current PM2.5 range: "
        f"{subset[CURRENT_PM25_COL].min():.4f} - "
        f"{subset[CURRENT_PM25_COL].max():.4f} µg/m³"
    )

    print(
        f"Mean current PM2.5: "
        f"{subset[CURRENT_PM25_COL].mean():.4f} µg/m³"
    )


# ================================================================
# 9. MODEL PERFORMANCE BY POLLUTION CONDITION
# ================================================================

print("\n" + "=" * 100)
print("MODEL PERFORMANCE BY POLLUTION CONDITION")
print("=" * 100)

records = []

for condition in CONDITION_NAMES:

    subset = results[
        results["Pollution_condition"] == condition
    ].copy()

    if len(subset) == 0:
        continue

    actual = subset[ACTUAL_COL].to_numpy()

    print("\n" + "-" * 100)

    print(
        f"{condition.upper()} POLLUTION "
        f"({len(subset):,} observations)"
    )

    print("-" * 100)

    for model_name, prediction_col in MODELS.items():

        predicted = subset[prediction_col].to_numpy()

        metrics = calculate_metrics(
            actual,
            predicted
        )

        record = {
            "Pollution_condition": condition,
            "Model": model_name,
            "Samples": len(subset),
            "PM25_min": subset[CURRENT_PM25_COL].min(),
            "PM25_max": subset[CURRENT_PM25_COL].max(),
            "PM25_mean": subset[CURRENT_PM25_COL].mean(),
            **metrics,
        }

        records.append(record)

        print(f"\nMODEL: {model_name}")

        print(f"MAE:                  {metrics['MAE']:.6f}")

        print(f"RMSE:                 {metrics['RMSE']:.6f}")

        print(f"R²:                   {metrics['R2']:.6f}")

        print(
            f"Direction accuracy:   "
            f"{metrics['Direction_accuracy']:.4f}"
        )

        print(
            f"Balanced accuracy:    "
            f"{metrics['Balanced_accuracy']:.4f}"
        )

        print(
            f"Macro F1:             "
            f"{metrics['Macro_F1']:.4f}"
        )

        print(
            f"Exact-zero predictions: "
            f"{metrics['Exact_zero_predictions']}"
        )


# ================================================================
# 10. PERFORMANCE VARIABILITY SUMMARY
# ================================================================

output_df = pd.DataFrame(records)

metric_columns = [
    "MAE",
    "RMSE",
    "R2",
    "Direction_accuracy",
    "Balanced_accuracy",
    "Macro_F1",
]

print("\n" + "=" * 100)
print("PERFORMANCE VARIABILITY ACROSS POLLUTION CONDITIONS")
print("=" * 100)

for model_name in MODELS:

    model_df = output_df[
        output_df["Model"] == model_name
    ]

    print(f"\nMODEL: {model_name}")

    print("-" * 85)

    for metric in metric_columns:

        values = model_df[metric].dropna()

        if len(values) == 0:
            continue

        print(
            f"{metric:25s} "
            f"Mean: {values.mean():.6f} | "
            f"Std: {values.std(ddof=0):.6f} | "
            f"Min: {values.min():.6f} | "
            f"Max: {values.max():.6f}"
        )


# ================================================================
# 11. HGB VS RIDGE COMPARISON
# ================================================================

print("\n" + "=" * 100)
print("HGB VS RIDGE: CONDITION-BY-CONDITION COMPARISON")
print("=" * 100)

for condition in CONDITION_NAMES:

    condition_df = output_df[
        output_df["Pollution_condition"] == condition
    ]

    if set(condition_df["Model"]) != {"Ridge", "HGB"}:
        continue

    ridge = condition_df[
        condition_df["Model"] == "Ridge"
    ].iloc[0]

    hgb = condition_df[
        condition_df["Model"] == "HGB"
    ].iloc[0]

    print(f"\n{condition.upper()}")

    print(
        f"MAE improvement: "
        f"{ridge['MAE'] - hgb['MAE']:.6f}"
    )

    print(
        f"RMSE improvement: "
        f"{ridge['RMSE'] - hgb['RMSE']:.6f}"
    )

    print(
        f"R² improvement: "
        f"{hgb['R2'] - ridge['R2']:.6f}"
    )

    print(
        f"Direction accuracy improvement: "
        f"{hgb['Direction_accuracy'] - ridge['Direction_accuracy']:.4f}"
    )


# ================================================================
# 12. SAVE ONE CSV
# ================================================================

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True
)

output_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ================================================================
# 13. FINAL REPORT
# ================================================================

print("\n" + "=" * 100)
print("EXPERIMENT COMPLETED")
print("=" * 100)

print(f"Input predictions: {PREDICTIONS_PATH}")

print(f"Raw dataset:       {DATASET_PATH}")

print(f"Output file:       {OUTPUT_PATH}")

print("\nModels evaluated:")

for model_name in MODELS:
    print(f"  - {model_name}")

print("\nPollution conditions evaluated:")

for condition in CONDITION_NAMES:
    print(f"  - {condition}")

print(
    f"\nTotal evaluated observations: {len(results):,}"
)

print(
    f"Numerical values replaced with zero: {total_missing}"
)

print(
    f"Exact-zero actual variations: {actual_zero_count}"
)

print("\nModels retrained: NO")

print("Training-only concentration thresholds: YES")

print("Future PM2.5 used for grouping: NO")

print("Direction threshold: NONE (sign-based)")

print("Exact-zero predicted variations: assigned to Decrease")

print("Missing numerical values replaced with zero: YES")

print("\nResearch question:")

print(
    "Does the model predict PM2.5 evolution equally well "
    "across different current pollution concentration levels?"
)

print("\n" + "=" * 100)
