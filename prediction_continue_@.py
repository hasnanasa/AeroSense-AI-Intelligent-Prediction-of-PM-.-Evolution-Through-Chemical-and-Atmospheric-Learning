
# ================================================================
# PM2.5 TEMPORAL ROBUSTNESS EVALUATION
#
# Objective:
# Evaluate whether existing model predictions remain reliable
# across different chronological periods.
#
# Models:
#   1. Ridge
#   2. HGB
#
# IMPORTANT:
#   - No model retraining.
#   - No feature engineering.
#   - No new train/test split.
#   - Uses existing prediction_results.csv.
#   - Missing numerical values replaced with 0.
#   - Binary direction: Increase / Decrease.
#   - No stability threshold.
#
# OUTPUT:
#   pm25_prediction_results/
#       temporal_robustness_results.csv
# ================================================================

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)


# ================================================================
# 1. CONFIGURATION
# ================================================================

INPUT_FILE = Path(
    "pm25_prediction_results/prediction_results.csv"
)

OUTPUT_FILE = Path(
    "pm25_prediction_results/temporal_robustness_results.csv"
)

TIME_COLUMN = "timestamp"
ACTUAL_COLUMN = "actual_delta"

MODELS = {
    "Ridge": "Ridge_predicted_delta",
    "HGB": "HGB_predicted_delta"
}

DIRECTION_LABELS = ["Decrease", "Increase"]


# ================================================================
# 2. LOAD EXISTING PREDICTIONS
# ================================================================

print("\nLoading existing prediction results...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Prediction file not found: {INPUT_FILE.resolve()}"
    )

df = pd.read_csv(INPUT_FILE)

required_columns = [
    TIME_COLUMN,
    ACTUAL_COLUMN
] + list(MODELS.values())

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

# Parse timestamps.
df[TIME_COLUMN] = pd.to_datetime(
    df[TIME_COLUMN],
    errors="coerce"
)

# Convert numerical columns.
numeric_columns = [
    ACTUAL_COLUMN
] + list(MODELS.values())

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Replace infinite values with NaN before zero replacement.
df[numeric_columns] = df[numeric_columns].replace(
    [np.inf, -np.inf],
    np.nan
)

# Count missing values before replacement.
print("\nMissing numerical values before replacement:")

missing_counts = df[numeric_columns].isna().sum()

print(missing_counts.to_string())

total_missing = int(missing_counts.sum())

# Replace every missing numerical value with zero.
df[numeric_columns] = df[numeric_columns].fillna(0)

print("\nTotal numerical values replaced with zero:", total_missing)

print("\nRemaining numerical NaNs:")

print(
    df[numeric_columns].isna().sum().to_string()
)

# Invalid timestamps cannot be used for temporal evaluation.
invalid_timestamps = int(
    df[TIME_COLUMN].isna().sum()
)

if invalid_timestamps > 0:

    print(
        "\nRemoving rows with invalid timestamps:",
        invalid_timestamps
    )

df = (
    df.dropna(subset=[TIME_COLUMN])
      .sort_values(TIME_COLUMN)
      .reset_index(drop=True)
)

if df.empty:
    raise ValueError("No valid prediction observations found.")

if df[TIME_COLUMN].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")

print("\nObservations:", len(df))
print("Start:", df[TIME_COLUMN].min())
print("End:", df[TIME_COLUMN].max())


# ================================================================
# 3. DEFINE BINARY DIRECTION
# ================================================================

# Positive variation = Increase
# Negative variation = Decrease
#
# Exact-zero actual variations are excluded from directional
# evaluation because they have no positive or negative direction.
#
# For an exact-zero prediction, the tie convention is Decrease.
# Its frequency is reported separately.

actual_zero_count = int(
    (df[ACTUAL_COLUMN] == 0).sum()
)

print("\nExact-zero actual variations:", actual_zero_count)

direction_data = df[
    df[ACTUAL_COLUMN] != 0
].copy()

if direction_data.empty:
    raise ValueError(
        "No nonzero actual variations available."
    )


def classify_direction(values):

    values = np.asarray(values)

    return np.where(
        values > 0,
        "Increase",
        "Decrease"
    )


# ================================================================
# 4. DEFINE CHRONOLOGICAL PERIODS
# ================================================================

# Quarterly periods are defined from the calendar.
# The first period may be partial because the test set starts
# in October 2024.

df["period"] = df[TIME_COLUMN].dt.to_period("Q")

direction_data["period"] = (
    direction_data[TIME_COLUMN].dt.to_period("Q")
)

periods = sorted(df["period"].unique())

print("\n" + "=" * 65)
print("CHRONOLOGICAL PERIODS")
print("=" * 65)

for period in periods:

    subset = df[df["period"] == period]

    print(
        f"{period}: "
        f"{len(subset)} observations | "
        f"{subset[TIME_COLUMN].min()} to "
        f"{subset[TIME_COLUMN].max()}"
    )


# ================================================================
# 5. EVALUATE EACH MODEL IN EACH PERIOD
# ================================================================

results = []

for period in periods:

    period_df = direction_data[
        direction_data["period"] == period
    ].copy()

    if len(period_df) == 0:
        continue

    y_true = period_df[ACTUAL_COLUMN].to_numpy()

    for model_name, prediction_column in MODELS.items():

        y_pred = period_df[prediction_column].to_numpy()

        # Continuous prediction metrics.
        mae = mean_absolute_error(
            y_true,
            y_pred
        )

        rmse = np.sqrt(
            mean_squared_error(y_true, y_pred)
        )

        r2 = (
            r2_score(y_true, y_pred)
            if len(y_true) >= 2
            and np.unique(y_true).size >= 2
            else np.nan
        )

        # Binary direction metrics.
        true_direction = classify_direction(y_true)

        predicted_direction = classify_direction(y_pred)

        accuracy = accuracy_score(
            true_direction,
            predicted_direction
        )

        balanced_acc = balanced_accuracy_score(
            true_direction,
            predicted_direction
        )

        macro_f1 = f1_score(
            true_direction,
            predicted_direction,
            labels=DIRECTION_LABELS,
            average="macro",
            zero_division=0
        )

        # Additional descriptive information.
        increase_percentage = np.mean(
            true_direction == "Increase"
        ) * 100

        decrease_percentage = np.mean(
            true_direction == "Decrease"
        ) * 100

        predicted_zero_count = int(
            (y_pred == 0).sum()
        )

        results.append({

            "Period": str(period),

            "Model": model_name,

            "Samples": len(period_df),

            "Period_start": period_df[TIME_COLUMN].min(),

            "Period_end": period_df[TIME_COLUMN].max(),

            "Actual_increase_percentage":
                increase_percentage,

            "Actual_decrease_percentage":
                decrease_percentage,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2,

            "Direction_accuracy": accuracy,

            "Balanced_accuracy": balanced_acc,

            "Macro_F1": macro_f1,

            "Exact_zero_predictions":
                predicted_zero_count
        })


# ================================================================
# 6. DISPLAY RESULTS
# ================================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 75)
print("TEMPORAL ROBUSTNESS RESULTS")
print("=" * 75)

display_columns = [
    "Period",
    "Model",
    "Samples",
    "MAE",
    "RMSE",
    "R2",
    "Direction_accuracy",
    "Balanced_accuracy",
    "Macro_F1"
]

print(
    results_df[display_columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ================================================================
# 7. COMPARE PERFORMANCE VARIABILITY ACROSS PERIODS
# ================================================================

print("\n" + "=" * 75)
print("PERFORMANCE VARIABILITY ACROSS PERIODS")
print("=" * 75)

for model_name in MODELS:

    model_results = results_df[
        results_df["Model"] == model_name
    ]

    print(f"\n{model_name}")

    for metric in [
        "MAE",
        "RMSE",
        "R2",
        "Direction_accuracy",
        "Balanced_accuracy",
        "Macro_F1"
    ]:

        values = model_results[metric].dropna()

        if len(values) == 0:

            print(f"{metric}: No valid values")

            continue

        print(
            f"{metric}: "
            f"mean={values.mean():.4f}, "
            f"std={values.std(ddof=0):.4f}, "
            f"min={values.min():.4f}, "
            f"max={values.max():.4f}"
        )


# ================================================================
# 8. SAVE RESULTS
# ================================================================

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ================================================================
# 9. FINAL REPORT
# ================================================================

print("\n" + "=" * 65)
print("TEMPORAL ROBUSTNESS EXPERIMENT COMPLETED")
print("=" * 65)

print("Input:", INPUT_FILE.resolve())
print("Output:", OUTPUT_FILE.resolve())

print("Models evaluated:", len(MODELS))
print("Periods evaluated:", len(periods))

print("Total valid observations:", len(df))

print(
    "Observations used for direction evaluation:",
    len(direction_data)
)

print(
    "Exact-zero actual variations:",
    actual_zero_count
)

print(
    "Numerical values replaced with zero:",
    total_missing
)

print("Models retrained: No")
print("Feature engineering: No")
print("New train/test split: No")
print("Missing numerical values replaced with zero: Yes")
print("Saved files: 1")
