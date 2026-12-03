
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# 1. Load and prepare data
# --------------------------------------------------

DATA_PATH = "Casablanca_PM25_Complete_Dataset.csv"

PM = "PM25_RH35_GCC"
TIME = "timestamp"

components = [
    "NO", "NO2", "SO2", "NH3", "O3", "H2O2",
    "HNO3", "N2O5", "ISOP", "BENZ", "TOLU",
    "XYLE", "ALK4", "C2H6", "C3H8", "BCPI",
    "BCPO", "DST1", "DST2", "DST3", "DST4",
    "SALA", "SALC"
]

df = pd.read_csv(DATA_PATH)
df[TIME] = pd.to_datetime(df[TIME])

df = (
    df.sort_values(TIME)
      .drop_duplicates(TIME)
      .reset_index(drop=True)
)

# Only calculate changes across consecutive hours.
previous_time = df[TIME].shift(1)
next_time = df[TIME].shift(-1)

consecutive_previous = (
    (df[TIME] - previous_time) == pd.Timedelta(hours=1)
)

consecutive_next = (
    (next_time - df[TIME]) == pd.Timedelta(hours=1)
)

# --------------------------------------------------
# 2. Target: next-hour PM2.5 change
# --------------------------------------------------

df["target"] = df[PM].shift(-1) - df[PM]
df.loc[~consecutive_next, "target"] = np.nan

# --------------------------------------------------
# 3. Chemical evolution features
# --------------------------------------------------

chemical_features = []

for component in components:
    feature = f"{component}_change_1h"

    df[feature] = df[component] - df[component].shift(1)
    df.loc[~consecutive_previous, feature] = np.nan

    chemical_features.append(feature)

# --------------------------------------------------
# 4. Baseline features
# --------------------------------------------------

df["PM25_previous_change_1h"] = df[PM] - df[PM].shift(1)
df.loc[~consecutive_previous, "PM25_previous_change_1h"] = np.nan

baseline_features = [
    PM,
    "PM25_previous_change_1h",
    "wind_speed"
]

# Keep only the variables needed for this investigation.
all_features = baseline_features + chemical_features

data = df[[TIME, "target"] + all_features].replace(
    [np.inf, -np.inf], np.nan
).dropna().reset_index(drop=True)

# --------------------------------------------------
# 5. Chronological split with one-hour boundary purge
# --------------------------------------------------

split_index = int(len(data) * 0.80)
split_time = data.loc[split_index, TIME]

# The training target must not cross into the test period.
train = data[data[TIME] < split_time - pd.Timedelta(hours=1)]
test = data[data[TIME] >= split_time]

X_train = train[all_features]
y_train = train["target"]

X_test = test[all_features]
y_test = test["target"]

print("Training samples:", len(train))
print("Testing samples:", len(test))
print("Test begins:", split_time)

# --------------------------------------------------
# 6. Models and evaluation
# --------------------------------------------------

def make_model(model_type):
    if model_type == "Ridge":
        return make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0)
        )

    if model_type == "HGB":
        return HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42
        )

def evaluate(y_true, predictions):
    nonzero = y_true != 0

    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2_score(y_true, predictions),
        "Direction_accuracy": (
            np.mean(
                np.sign(y_true[nonzero]) ==
                np.sign(predictions[nonzero])
            )
            if nonzero.any() else np.nan
        )
    }

# --------------------------------------------------
# 7. Compare baseline, chemistry, and combined models
# --------------------------------------------------

feature_sets = {
    "Baseline": baseline_features,
    "Chemistry_only": chemical_features,
    "Combined": all_features
}

results = []
fitted_models = {}

for model_type in ["Ridge", "HGB"]:

    for set_name, features in feature_sets.items():

        model = make_model(model_type)

        model.fit(X_train[features], y_train)

        predictions = model.predict(X_test[features])

        metrics = evaluate(y_test, predictions)

        results.append({
            "Model": model_type,
            "Feature_set": set_name,
            **metrics
        })

        fitted_models[(model_type, set_name)] = model

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

# --------------------------------------------------
# 8. Drop-one-component test
# --------------------------------------------------

ablation_results = []

for model_type in ["Ridge", "HGB"]:

    # Reference: all baseline and chemical features.
    full_model = make_model(model_type)
    full_model.fit(X_train[all_features], y_train)

    full_predictions = full_model.predict(X_test[all_features])
    full_metrics = evaluate(y_test, full_predictions)

    for component_feature in chemical_features:

        reduced_features = [
            f for f in all_features
            if f != component_feature
        ]

        reduced_model = make_model(model_type)
        reduced_model.fit(
            X_train[reduced_features],
            y_train
        )

        reduced_predictions = reduced_model.predict(
            X_test[reduced_features]
        )

        reduced_metrics = evaluate(
            y_test, reduced_predictions
        )

        ablation_results.append({
            "Model": model_type,
            "Removed_component": component_feature,
            "MAE_increase": (
                reduced_metrics["MAE"] - full_metrics["MAE"]
            ),
            "RMSE_increase": (
                reduced_metrics["RMSE"] - full_metrics["RMSE"]
            ),
            "R2_decrease": (
                full_metrics["R2"] - reduced_metrics["R2"]
            )
        })

ablation_df = pd.DataFrame(ablation_results)

for model_type in ["Ridge", "HGB"]:

    print(f"\nDROP-ONE RESULTS: {model_type}")

    display_results = (
        ablation_df[ablation_df["Model"] == model_type]
        .sort_values("RMSE_increase", ascending=False)
    )

    print(display_results.round(5).to_string(index=False))

# --------------------------------------------------
# 9. Save results
# --------------------------------------------------

output_dir = "PM25_CHEMICAL_JOINT_INVESTIGATION"

import os
os.makedirs(output_dir, exist_ok=True)

results_df.to_csv(
    f"{output_dir}/model_comparison.csv",
    index=False
)

ablation_df.to_csv(
    f"{output_dir}/component_ablation.csv",
    index=False
)

print("\nResults saved in:", output_dir)
