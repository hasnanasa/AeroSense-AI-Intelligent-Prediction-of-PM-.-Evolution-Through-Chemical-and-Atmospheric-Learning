
# ================================================================
# PM2.5 NEXT-HOUR DIRECTION AND CONTINUOUS PREDICTION
#
# Objective:
# Predict next-hour PM2.5 variation:
#   Increase / Decrease
#
# Models:
#   1. HistGradientBoostingRegressor
#   2. Ridge Regression
#
# MISSING VALUES:
#   - Missing feature values are replaced with 0.
#   - The same zero-filled features are used by both models.
#   - Target values are never replaced with 0.
#
# FEATURES:
#   - Chemical concentrations
#   - Chemical hourly variations
#   - PM2.5 history
#   - Wind speed
#   - Composition-based indicators
#   - Pearson correlation representation
#   - Spearman correlation representation
#   - Pairwise signed mutual-information representation
#   - Component-to-PM2.5 relationships
#
# VALIDATION:
#   - Raw chronological split FIRST
#   - Training-only statistical calculations
#   - Exact hourly continuity checks
#   - No target crossing the train/test boundary
#   - No test-data fitting
#
# DIRECTION:
#   - Positive variation = Increase
#   - Negative variation = Decrease
#   - Exact-zero actual variations excluded from direction metrics
#   - Exact-zero predictions classified as Decrease
#
# OUTPUT:
#   pm25_prediction_results/
#       prediction_results.csv
# ================================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ================================================================
# 1. CONFIGURATION
# ================================================================

DATA_FILE = Path("Casablanca_PM25_Complete_Dataset.csv")

OUTPUT_DIR = Path("pm25_prediction_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TIME_COLUMN = "timestamp"
TARGET_COLUMN = "PM25_RH35_GCC"
WIND_COLUMN = "wind_speed"

TEST_FRACTION = 0.20
RANDOM_STATE = 42
MI_MAX_SAMPLES = 10000

DIRECTION_LABELS = [
    "Decrease",
    "Increase"
]

COMPONENTS = [
    "NO", "NO2", "SO2", "NH3", "O3", "H2O2",
    "HNO3", "N2O5", "ISOP", "BENZ", "TOLU",
    "XYLE", "ALK4", "C2H6", "C3H8", "BCPI",
    "BCPO", "DST1", "DST2", "DST3", "DST4",
    "SALA", "SALC"
]

DELTA_COLUMNS = [
    f"{component}_delta"
    for component in COMPONENTS
]

COMPOSITION_GROUPS = {
    "POM": {
        "components": [
            "ISOP", "BENZ", "TOLU", "XYLE",
            "ALK4", "C2H6", "C3H8"
        ],
        "weight": 0.34
    },
    "Black_Carbon": {
        "components": ["BCPI", "BCPO"],
        "weight": 0.18
    },
    "Sulfate": {
        "components": ["SO2"],
        "weight": 0.17
    },
    "Mineral_Dust": {
        "components": ["DST1", "DST2", "DST3", "DST4"],
        "weight": 0.09
    },
    "Sea_Salt": {
        "components": ["SALA", "SALC"],
        "weight": 0.06
    },
    "Nitrate": {
        "components": ["NO", "NO2", "HNO3", "N2O5"],
        "weight": 0.06
    },
    "Ammonium": {
        "components": ["NH3"],
        "weight": 0.06
    }
}


# ================================================================
# 2. LOAD AND VALIDATE RAW DATA
# ================================================================

print("\nLoading raw dataset...")

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_FILE.resolve()}"
    )

df = pd.read_csv(DATA_FILE)

required_columns = (
    [TIME_COLUMN, TARGET_COLUMN, WIND_COLUMN]
    + COMPONENTS
)

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

df[TIME_COLUMN] = pd.to_datetime(
    df[TIME_COLUMN],
    errors="coerce"
)

df = (
    df.dropna(subset=[TIME_COLUMN])
      .sort_values(TIME_COLUMN)
      .reset_index(drop=True)
)

if df[TIME_COLUMN].duplicated().any():
    raise ValueError(
        "Duplicate timestamps detected. Resolve duplicates "
        "before running the experiment."
    )

for column in [TARGET_COLUMN, WIND_COLUMN] + COMPONENTS:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

    df[column] = df[column].replace(
        [np.inf, -np.inf],
        np.nan
    )

# Negative pollutant concentrations are physically invalid.
for column in [TARGET_COLUMN] + COMPONENTS:

    df.loc[df[column] < 0, column] = np.nan

print("Raw observations:", len(df))
print("Start:", df[TIME_COLUMN].min())
print("End:", df[TIME_COLUMN].max())

print("\nOriginal missing values:")

print(
    df[COMPONENTS + [WIND_COLUMN]]
    .isna()
    .sum()
    .to_string()
)


# ================================================================
# 3. SPLIT RAW DATA FIRST
# ================================================================

split_position = int(
    len(df) * (1 - TEST_FRACTION)
)

if split_position < 2 or split_position >= len(df) - 1:
    raise ValueError("Invalid chronological split position.")

raw_train = df.iloc[:split_position].copy()
raw_test = df.iloc[split_position:].copy()

# Final training observation provides historical context
# for the first testing observation.

test_context = raw_train.iloc[[-1]].copy()

print("\n" + "=" * 65)
print("RAW CHRONOLOGICAL SPLIT")
print("=" * 65)

print("Raw training observations:", len(raw_train))
print("Raw testing observations:", len(raw_test))

print("Training start:", raw_train[TIME_COLUMN].min())
print("Training end:", raw_train[TIME_COLUMN].max())

print("Testing start:", raw_test[TIME_COLUMN].min())
print("Testing end:", raw_test[TIME_COLUMN].max())


# ================================================================
# 4. TEMPORAL FEATURE ENGINEERING
# ================================================================

def build_temporal_dataset(partition, context=None):

    partition = partition.copy()

    if context is not None:

        work = pd.concat(
            [context, partition],
            axis=0
        )

    else:

        work = partition.copy()

    work = work.sort_values(TIME_COLUMN).copy()

    previous_time = work[TIME_COLUMN].shift(1)

    work["has_previous_hour"] = (
        work[TIME_COLUMN] - previous_time
        == pd.Timedelta(hours=1)
    )

    # Chemical hourly variations.
    for component in COMPONENTS:

        previous_value = work[component].shift(1)

        valid_previous = (
            work["has_previous_hour"]
            & work[component].notna()
            & previous_value.notna()
        )

        work[f"{component}_delta"] = (
            work[component] - previous_value
        ).where(valid_previous)

    # Previous PM2.5 variation.
    previous_pm25 = work[TARGET_COLUMN].shift(1)

    work["PM25_previous_delta"] = (
        work[TARGET_COLUMN] - previous_pm25
    ).where(
        work["has_previous_hour"]
        & work[TARGET_COLUMN].notna()
        & previous_pm25.notna()
    )

    # Calculate next-hour target inside this partition only.
    next_partition_pm25 = (
        partition[TARGET_COLUMN].shift(-1)
    )

    next_partition_time = (
        partition[TIME_COLUMN].shift(-1)
    )

    target_valid = (
        (
            next_partition_time - partition[TIME_COLUMN]
        ) == pd.Timedelta(hours=1)
    ) & (
        partition[TARGET_COLUMN].notna()
    ) & (
        next_partition_pm25.notna()
    )

    partition_target = (
        next_partition_pm25 - partition[TARGET_COLUMN]
    ).where(target_valid)

    # Exclude context row from resulting samples.
    partition_times = partition[TIME_COLUMN].to_numpy()

    result = work.loc[
        work[TIME_COLUMN].isin(partition_times)
    ].copy()

    target_by_time = pd.Series(
        partition_target.to_numpy(),
        index=partition[TIME_COLUMN]
    )

    result["target_delta"] = (
        result[TIME_COLUMN].map(target_by_time)
    )

    # Require a valid previous hour and next-hour target.
    result = result[
        result["has_previous_hour"]
        & result["target_delta"].notna()
    ].copy()

    result = result.reset_index(drop=True)

    return result


print("\nBuilding training temporal features...")

train_data = build_temporal_dataset(raw_train)

print("Building testing temporal features...")

test_data = build_temporal_dataset(
    raw_test,
    context=test_context
)

if len(train_data) == 0 or len(test_data) == 0:

    raise ValueError(
        "No valid training or testing samples. "
        "Check missing timestamps and PM2.5 values."
    )

print("\nValid training samples:", len(train_data))
print("Valid testing samples:", len(test_data))

print(
    "Training feature period:",
    train_data[TIME_COLUMN].min(),
    "to",
    train_data[TIME_COLUMN].max()
)

print(
    "Testing feature period:",
    test_data[TIME_COLUMN].min(),
    "to",
    test_data[TIME_COLUMN].max()
)


# ================================================================
# 5. DEFINE TARGETS
# ================================================================

def classify_direction(values):

    values = np.asarray(values)

    return np.where(
        values > 0,
        "Increase",
        "Decrease"
    )


y_train = train_data["target_delta"].to_numpy(dtype=float)
y_test = test_data["target_delta"].to_numpy(dtype=float)

# Continuous regression uses every valid target.
# Direction evaluation excludes exact-zero actual variations.

direction_mask = y_test != 0

if not direction_mask.any():

    raise ValueError(
        "No nonzero actual variations available for "
        "binary direction evaluation."
    )

true_direction = classify_direction(
    y_test[direction_mask]
)

print("\nExact-zero training variations:", int(np.sum(y_train == 0)))
print("Exact-zero testing variations:", int(np.sum(y_test == 0)))

print(
    "Nonzero testing variations:",
    int(direction_mask.sum())
)


# ================================================================
# 6. ZERO-REPLACE MISSING FEATURE VALUES
# ================================================================

print("\nApplying zero replacement to feature values...")

# This is the chosen experimental assumption:
# a missing feature measurement is represented as zero.
#
# Target values are NOT imputed.
# All chemical columns are retained.

def zero_fill_features(frame):

    result = frame.copy()

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return result.fillna(0.0)


# Chemical concentrations.
Xc_train = zero_fill_features(
    train_data[COMPONENTS]
)

Xc_test = zero_fill_features(
    test_data[COMPONENTS]
)

# Chemical hourly variations.
Xd_train = zero_fill_features(
    train_data[DELTA_COLUMNS]
)

Xd_test = zero_fill_features(
    test_data[DELTA_COLUMNS]
)

# PM2.5 history.
pm25_history_train = zero_fill_features(
    train_data[
        [TARGET_COLUMN, "PM25_previous_delta"]
    ].rename(
        columns={
            TARGET_COLUMN: "PM25_current"
        }
    )
)

pm25_history_test = zero_fill_features(
    test_data[
        [TARGET_COLUMN, "PM25_previous_delta"]
    ].rename(
        columns={
            TARGET_COLUMN: "PM25_current"
        }
    )
)

# Atmospheric influence.
atmosphere_train = zero_fill_features(
    train_data[[WIND_COLUMN]]
)

atmosphere_test = zero_fill_features(
    test_data[[WIND_COLUMN]]
)

print(
    "Training concentration NaNs remaining:",
    int(Xc_train.isna().sum().sum())
)

print(
    "Testing concentration NaNs remaining:",
    int(Xc_test.isna().sum().sum())
)

print(
    "Training variation NaNs remaining:",
    int(Xd_train.isna().sum().sum())
)

print(
    "Testing variation NaNs remaining:",
    int(Xd_test.isna().sum().sum())
)


# ================================================================
# 7. BASIC FEATURE GROUPS
# ================================================================

feature_groups_train = {}
feature_groups_test = {}

feature_groups_train["concentrations"] = Xc_train.copy()
feature_groups_test["concentrations"] = Xc_test.copy()

feature_groups_train["chemical_variations"] = Xd_train.copy()
feature_groups_test["chemical_variations"] = Xd_test.copy()

feature_groups_train["pm25_history"] = (
    pm25_history_train
)

feature_groups_test["pm25_history"] = (
    pm25_history_test
)

feature_groups_train["atmosphere"] = (
    atmosphere_train
)

feature_groups_test["atmosphere"] = (
    atmosphere_test
)


# ================================================================
# 8. COMPOSITION INDICATORS
# ================================================================

# Composition statistics are calculated from training data only.
# The group weights are approximate reference weights.

composition_stats = {}

for group_name, definition in COMPOSITION_GROUPS.items():

    members = definition["components"]

    means = Xc_train[members].mean()

    stds = Xc_train[members].std()

    stds = stds.mask(stds == 0, 1.0)

    composition_stats[group_name] = {
        "mean": means,
        "std": stds,
        "weight": definition["weight"]
    }


def build_composition_features(frame):

    result = {}

    for group_name, definition in COMPOSITION_GROUPS.items():

        members = definition["components"]

        stats = composition_stats[group_name]

        standardized = (
            (frame[members] - stats["mean"])
            / stats["std"]
        )

        result[f"composition_{group_name}"] = (
            standardized.mean(axis=1)
            * stats["weight"]
        )

    return pd.DataFrame(
        result,
        index=frame.index
    )


composition_train = build_composition_features(Xc_train)
composition_test = build_composition_features(Xc_test)

feature_groups_train["composition"] = composition_train
feature_groups_test["composition"] = composition_test


# ================================================================
# 9. TRAINING-ONLY CHEMICAL CORRELATIONS
# ================================================================

print("\nCalculating training-only correlations...")

pearson_matrix = (
    Xc_train.corr(method="pearson")
    .fillna(0.0)
    .to_numpy()
)

spearman_matrix = (
    Xc_train.corr(method="spearman")
    .fillna(0.0)
    .to_numpy()
)

# Pairwise mutual information.
# Each component pair is calculated using training data only.
# The resulting matrix is symmetric.

print("Calculating pairwise mutual information...")

n_components = len(COMPONENTS)

mi_values = np.zeros(
    (n_components, n_components)
)

for i in range(n_components):

    for j in range(i + 1, n_components):

        component_a = COMPONENTS[i]
        component_b = COMPONENTS[j]

        pair_data = Xc_train[
            [component_a, component_b]
        ]

        if (
            pair_data[component_a].nunique() < 2
            or pair_data[component_b].nunique() < 2
        ):
            continue

        if len(pair_data) > MI_MAX_SAMPLES:

            pair_data = pair_data.sample(
                n=MI_MAX_SAMPLES,
                random_state=RANDOM_STATE
            )

        mi = mutual_info_regression(
            pair_data[[component_a]],
            pair_data[component_b],
            random_state=RANDOM_STATE
        )[0]

        mi_values[i, j] = mi
        mi_values[j, i] = mi


mi_max = max(mi_values.max(), 1e-12)

# MI itself has no sign.
# Spearman supplies the sign for this engineered representation.

mi_signed_matrix = (
    mi_values / mi_max
) * np.sign(spearman_matrix)


# ================================================================
# 10. COMPONENT-TO-PM2.5 RELATIONSHIPS
# ================================================================

print("\nCalculating component-to-PM2.5 relationships...")

pm_train = train_data[TARGET_COLUMN].reset_index(drop=True)

component_pm_pearson = np.zeros(n_components)
component_pm_spearman = np.zeros(n_components)
mi_pm = np.zeros(n_components)

for i, component in enumerate(COMPONENTS):

    component_values = Xc_train[component].reset_index(drop=True)

    pair_data = pd.DataFrame({
        "component": component_values,
        "PM25": pm_train
    })

    if (
        pair_data["component"].nunique() < 2
        or pair_data["PM25"].nunique() < 2
    ):
        continue

    component_pm_pearson[i] = (
        pair_data["component"].corr(
            pair_data["PM25"],
            method="pearson"
        )
    )

    component_pm_spearman[i] = (
        pair_data["component"].corr(
            pair_data["PM25"],
            method="spearman"
        )
    )

    mi_data = pair_data

    if len(mi_data) > MI_MAX_SAMPLES:

        mi_data = mi_data.sample(
            n=MI_MAX_SAMPLES,
            random_state=RANDOM_STATE
        )

    mi_pm[i] = mutual_info_regression(
        mi_data[["component"]],
        mi_data["PM25"],
        random_state=RANDOM_STATE
    )[0]


component_pm_pearson = np.nan_to_num(
    component_pm_pearson
)

component_pm_spearman = np.nan_to_num(
    component_pm_spearman
)

mi_pm_max = max(mi_pm.max(), 1e-12)

mi_pm_signed = (
    mi_pm / mi_pm_max
) * np.sign(component_pm_spearman)


# ================================================================
# 11. CORRELATION-AWARE FEATURES
# ================================================================

# Standardization statistics are learned from training data only.

concentration_means = Xc_train.mean()

concentration_stds = (
    Xc_train.std().mask(Xc_train.std() == 0, 1.0)
)

delta_means = Xd_train.mean()

delta_stds = (
    Xd_train.std().mask(Xd_train.std() == 0, 1.0)
)


def correlation_features(
    X_concentration_raw,
    X_delta_raw
):

    X_concentration = (
        (X_concentration_raw - concentration_means)
        / concentration_stds
    ).to_numpy()

    X_delta = (
        (X_delta_raw - delta_means)
        / delta_stds
    ).to_numpy()

    result = {}

    matrices = {
        "pearson": pearson_matrix,
        "spearman": spearman_matrix,
        "signed_MI": mi_signed_matrix
    }

    for name, matrix in matrices.items():

        H_concentration = (
            X_concentration @ matrix.T
        )

        H_delta = (
            X_delta @ matrix.T
        )

        for i, component in enumerate(COMPONENTS):

            result[f"{name}_state_{component}"] = (
                H_concentration[:, i]
            )

            result[f"{name}_delta_{component}"] = (
                H_delta[:, i]
            )

    result["PM25_corr_pearson_state"] = (
        X_concentration @ component_pm_pearson
    )

    result["PM25_corr_spearman_state"] = (
        X_concentration @ component_pm_spearman
    )

    result["PM25_corr_MI_state"] = (
        X_concentration @ mi_pm_signed
    )

    result["PM25_corr_pearson_delta"] = (
        X_delta @ component_pm_pearson
    )

    result["PM25_corr_spearman_delta"] = (
        X_delta @ component_pm_spearman
    )

    result["PM25_corr_MI_delta"] = (
        X_delta @ mi_pm_signed
    )

    return pd.DataFrame(result)


correlation_train = correlation_features(
    Xc_train,
    Xd_train
)

correlation_test = correlation_features(
    Xc_test,
    Xd_test
)

correlation_train.index = train_data.index
correlation_test.index = test_data.index

feature_groups_train["correlation"] = correlation_train
feature_groups_test["correlation"] = correlation_test


# ================================================================
# 12. ASSEMBLE FEATURE MATRICES
# ================================================================

def assemble_features(feature_groups):

    result = pd.concat(
        list(feature_groups.values()),
        axis=1
    )

    if result.columns.duplicated().any():

        duplicates = result.columns[
            result.columns.duplicated()
        ].tolist()

        raise ValueError(
            f"Duplicate feature names: {duplicates}"
        )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Final zero replacement for every feature group.
    return result.fillna(0.0)


X_train = assemble_features(feature_groups_train)
X_test = assemble_features(feature_groups_test)

if list(X_train.columns) != list(X_test.columns):
    raise ValueError(
        "Training and testing feature columns do not match."
    )

# Keep every original chemical feature.
# Constant features are retained as well.

if X_train.empty:
    raise ValueError("No usable features remain.")

print("\nFinal feature count:", X_train.shape[1])

print(
    "All 23 concentration features retained:",
    all(c in X_train.columns for c in COMPONENTS)
)

print(
    "All 23 chemical variation features retained:",
    all(c in X_train.columns for c in DELTA_COLUMNS)
)

print(
    "Training remaining NaNs:",
    int(X_train.isna().sum().sum())
)

print(
    "Testing remaining NaNs:",
    int(X_test.isna().sum().sum())
)


# ================================================================
# 13. DEFINE MODELS
# ================================================================

# Both models receive exactly the same zero-filled features.
# No additional imputation is necessary.

models = {

    "Ridge": Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=100.0))
    ]),

    "HGB": HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=RANDOM_STATE
    )
}


# ================================================================
# 14. TRAIN AND EVALUATE
# ================================================================

results = []
prediction_frames = {}

for model_name, model in models.items():

    print("\n" + "=" * 65)
    print("TRAINING:", model_name)
    print("=" * 65)

    model.fit(
        X_train,
        y_train
    )

    predicted_delta = model.predict(
        X_test
    )

    # Continuous metrics use every valid test observation.
    mae = mean_absolute_error(
        y_test,
        predicted_delta
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predicted_delta
        )
    )

    if (
        len(y_test) >= 2
        and np.unique(y_test).size >= 2
    ):

        r2 = r2_score(
            y_test,
            predicted_delta
        )

    else:

        r2 = np.nan

    # Binary direction metrics exclude exact-zero actuals.
    predicted_direction = classify_direction(
        predicted_delta[direction_mask]
    )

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

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Direction_accuracy": accuracy,
        "Balanced_accuracy": balanced_acc,
        "Macro_F1": macro_f1
    })

    print("\nRegression metrics — all test observations")

    print("MAE:", round(mae, 5))
    print("RMSE:", round(rmse, 5))
    print("R2:", round(r2, 5))

    print("\nDirection metrics — nonzero actual variations")

    print("Accuracy:", round(accuracy, 5))
    print("Balanced accuracy:", round(balanced_acc, 5))
    print("Macro F1:", round(macro_f1, 5))

    print("\nClassification report")

    print(
        classification_report(
            true_direction,
            predicted_direction,
            labels=DIRECTION_LABELS,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        true_direction,
        predicted_direction,
        labels=DIRECTION_LABELS
    )

    print("\nConfusion matrix")

    print(
        pd.DataFrame(
            cm,
            index=[
                "True_Decrease",
                "True_Increase"
            ],
            columns=[
                "Predicted_Decrease",
                "Predicted_Increase"
            ]
        )
    )

    # Save directions for every test observation.
    # Exact-zero predictions follow the Decrease convention.

    all_predicted_direction = classify_direction(
        predicted_delta
    )

    prediction_frames[model_name] = pd.DataFrame({
        f"{model_name}_predicted_delta":
            predicted_delta,

        f"{model_name}_predicted_direction":
            all_predicted_direction,

        f"{model_name}_predicted_PM25_next_hour": (
            test_data[TARGET_COLUMN].to_numpy()
            + predicted_delta
        )
    })


# ================================================================
# 15. MODEL COMPARISON
# ================================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)


# ================================================================
# 16. FEATURE GROUP ABLATION
# ================================================================

# HGB ablation uses the same zero-filled feature matrices.
# No separate imputation is applied.

ablation_results = []

for group_name, group_frame in feature_groups_train.items():

    excluded_features = group_frame.columns

    remaining_columns = [
        column for column in X_train.columns
        if column not in excluded_features
    ]

    if not remaining_columns:
        continue

    ablation_model = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=RANDOM_STATE
    )

    ablation_model.fit(
        X_train[remaining_columns],
        y_train
    )

    prediction = ablation_model.predict(
        X_test[remaining_columns]
    )

    direction = classify_direction(
        prediction[direction_mask]
    )

    ablation_results.append({
        "Excluded_group": group_name,

        "MAE": mean_absolute_error(
            y_test,
            prediction
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_test,
                prediction
            )
        ),

        "R2": (
            r2_score(y_test, prediction)
            if len(y_test) >= 2
            and np.unique(y_test).size >= 2
            else np.nan
        ),

        "Direction_accuracy": accuracy_score(
            true_direction,
            direction
        ),

        "Balanced_accuracy": balanced_accuracy_score(
            true_direction,
            direction
        ),

        "Macro_F1": f1_score(
            true_direction,
            direction,
            labels=DIRECTION_LABELS,
            average="macro",
            zero_division=0
        )
    })


ablation_df = pd.DataFrame(ablation_results)

print("\n" + "=" * 65)
print("FEATURE GROUP ABLATION — HGB")
print("=" * 65)

if not ablation_df.empty:

    print(
        ablation_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.5f}"
        )
    )


# ================================================================
# 17. SAVE ONLY THE PREDICTION RESULTS
# ================================================================

prediction_output = pd.DataFrame({

    "timestamp":
        test_data[TIME_COLUMN].to_numpy(),

    "observed_PM25":
        test_data[TARGET_COLUMN].to_numpy(),

    "actual_delta":
        y_test,

    "actual_direction":
        classify_direction(y_test)
})

for model_name, prediction_frame in prediction_frames.items():

    for column in prediction_frame.columns:

        prediction_output[column] = (
            prediction_frame[column].to_numpy()
        )


output_file = OUTPUT_DIR / "prediction_results.csv"

prediction_output.to_csv(
    output_file,
    index=False
)


# ================================================================
# 18. FINAL VALIDATION REPORT
# ================================================================

print("\n" + "=" * 70)
print("EXPERIMENT COMPLETED")
print("=" * 70)

print("Input:", DATA_FILE.resolve())
print("Prediction file:", output_file.resolve())

print("Saved files: 1")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Features:", X_train.shape[1])

print("Chemical concentration features:", len(COMPONENTS))
print("Chemical variation features:", len(DELTA_COLUMNS))

print(
    "Training feature NaNs:",
    int(X_train.isna().sum().sum())
)

print(
    "Testing feature NaNs:",
    int(X_test.isna().sum().sum())
)

print(
    "Exact-zero actual test variations:",
    int(np.sum(y_test == 0))
)

print(
    "Nonzero actual test variations:",
    int(direction_mask.sum())
)

print("Missing feature replacement: 0")
print("Target imputation: None")

print("Ridge and HGB use the same feature values.")
print("Statistical relationships fitted on training data only.")
print("No target crossing the train/test boundary.")
print("No test-data fitting.")
