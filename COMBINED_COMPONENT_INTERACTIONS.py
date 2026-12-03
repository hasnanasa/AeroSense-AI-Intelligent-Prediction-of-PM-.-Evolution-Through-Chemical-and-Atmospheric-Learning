
import os
import warnings
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

FILE_PATH = "Casablanca_PM25_Complete_Dataset.csv"
TARGET = "PM25_RH35_GCC"

COMPONENTS = [
    "NO", "NO2", "SO2", "NH3", "O3", "H2O2",
    "HNO3", "N2O5", "ISOP", "BENZ", "TOLU",
    "XYLE", "ALK4", "C2H6", "C3H8", "BCPI",
    "BCPO", "DST1", "DST2", "DST3", "DST4",
    "SALA", "SALC"
]

OUTPUT_DIR = "COMBINED_COMPONENT_INTERACTIONS"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTER_SPLITS = 5
INNER_SPLITS = 3

# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

df = pd.read_csv(FILE_PATH)

required_columns = ["timestamp", TARGET] + COMPONENTS
missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

for col in COMPONENTS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["timestamp", TARGET])
df = df.sort_values("timestamp").reset_index(drop=True)

# PM2.5 concentrations must be finite and nonnegative.
df = df[np.isfinite(df[TARGET])]
df = df[df[TARGET] >= 0].reset_index(drop=True)

X = df[COMPONENTS].replace([np.inf, -np.inf], np.nan)
y = df[TARGET].to_numpy()

# Log transformation handles the strongly right-skewed target.
y_log = np.log1p(y)

print("\n========== DATASET ==========")
print("Samples:", len(df))
print("Components:", len(COMPONENTS))
print("Number of possible pairwise interactions:",
      len(COMPONENTS) * (len(COMPONENTS) - 1) // 2)
print("PM2.5 minimum:", y.min())
print("PM2.5 maximum:", y.max())
print("PM2.5 median:", np.median(y))
print("Missing component values:", X.isna().sum().sum())

# ============================================================
# 3. MODEL CONSTRUCTION
# ============================================================

def build_model(interactions):
    """
    interactions=False:
        Main effects only.

    interactions=True:
        Main effects + pairwise component interactions.
    """

    degree = 2 if interactions else 1

    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("input_scaler", StandardScaler()),

        ("polynomial", PolynomialFeatures(
            degree=degree,
            interaction_only=True,
            include_bias=False
        )),

        ("feature_scaler", StandardScaler()),

        ("model", ElasticNet(
            max_iter=20000,
            tol=1e-4,
            selection="cyclic"
        ))
    ])


PARAM_GRID = {
    "model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
    "model__l1_ratio": [0.2, 0.5, 0.8, 1.0]
}


def tune_model(X_train, y_train, interactions):
    model = build_model(interactions)

    search = GridSearchCV(
        estimator=model,
        param_grid=PARAM_GRID,
        scoring="neg_mean_absolute_error",
        cv=TimeSeriesSplit(n_splits=INNER_SPLITS),
        n_jobs=-1,
        refit=True
    )

    search.fit(X_train, y_train)

    return search


# ============================================================
# 4. TEMPORAL VALIDATION
# ============================================================

outer_cv = TimeSeriesSplit(n_splits=OUTER_SPLITS)

results = []

print("\n========== TEMPORAL VALIDATION ==========")

for fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(X), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y_log[train_idx]
    y_test = y[ test_idx ]

    print(f"\nFold {fold}")

    # ------------------------------
    # Model A: Main effects
    # ------------------------------

    main_search = tune_model(
        X_train, y_train, interactions=False
    )

    main_predictions = np.expm1(
        main_search.predict(X_test)
    )

    main_predictions = np.maximum(main_predictions, 0)

    # ------------------------------
    # Model B: Main effects + interactions
    # ------------------------------

    interaction_search = tune_model(
        X_train, y_train, interactions=True
    )

    interaction_predictions = np.expm1(
        interaction_search.predict(X_test)
    )

    interaction_predictions = np.maximum(
        interaction_predictions, 0
    )

    # ------------------------------
    # Evaluation
    # ------------------------------

    main_mae = mean_absolute_error(
        y_test, main_predictions
    )

    interaction_mae = mean_absolute_error(
        y_test, interaction_predictions
    )

    main_rmse = np.sqrt(
        mean_squared_error(y_test, main_predictions)
    )

    interaction_rmse = np.sqrt(
        mean_squared_error(y_test, interaction_predictions)
    )

    main_r2 = r2_score(y_test, main_predictions)

    interaction_r2 = r2_score(
        y_test, interaction_predictions
    )

    results.append({
        "fold": fold,

        "main_MAE": main_mae,
        "interaction_MAE": interaction_mae,

        "main_RMSE": main_rmse,
        "interaction_RMSE": interaction_rmse,

        "main_R2": main_r2,
        "interaction_R2": interaction_r2,

        "main_best_alpha":
            main_search.best_params_["model__alpha"],

        "interaction_best_alpha":
            interaction_search.best_params_["model__alpha"],

        "interaction_best_l1_ratio":
            interaction_search.best_params_["model__l1_ratio"]
    })

    print(
        f"Main effects:       "
        f"MAE={main_mae:.4f}, "
        f"RMSE={main_rmse:.4f}, "
        f"R2={main_r2:.4f}"
    )

    print(
        f"With interactions:  "
        f"MAE={interaction_mae:.4f}, "
        f"RMSE={interaction_rmse:.4f}, "
        f"R2={interaction_r2:.4f}"
    )

    print(
        f"MAE improvement: "
        f"{main_mae - interaction_mae:.4f}"
    )


# ============================================================
# 5. SAVE VALIDATION RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "temporal_validation.csv"),
    index=False
)

summary = pd.DataFrame({
    "model": ["Main effects", "Main effects + interactions"],

    "mean_MAE": [
        results_df["main_MAE"].mean(),
        results_df["interaction_MAE"].mean()
    ],

    "mean_RMSE": [
        results_df["main_RMSE"].mean(),
        results_df["interaction_RMSE"].mean()
    ],

    "mean_R2": [
        results_df["main_R2"].mean(),
        results_df["interaction_R2"].mean()
    ]
})

summary.to_csv(
    os.path.join(OUTPUT_DIR, "model_comparison.csv"),
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(summary.to_string(index=False))

mae_improvement = (
    results_df["main_MAE"].mean()
    - results_df["interaction_MAE"].mean()
)

rmse_improvement = (
    results_df["main_RMSE"].mean()
    - results_df["interaction_RMSE"].mean()
)

print("\nMean MAE improvement:", mae_improvement)
print("Mean RMSE improvement:", rmse_improvement)

# ============================================================
# 6. FIT FINAL INTERACTION MODEL
#    AND EXTRACT SELECTED INTERACTIONS
# ============================================================

print("\n========== FINAL INTERACTION ANALYSIS ==========")

final_search = tune_model(
    X, y_log, interactions=True
)

final_model = final_search.best_estimator_

polynomial = final_model.named_steps["polynomial"]
elastic_net = final_model.named_steps["model"]

feature_names = polynomial.get_feature_names_out(COMPONENTS)
coefficients = elastic_net.coef_

coefficient_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefficients
})

coefficient_df["absolute_coefficient"] = (
    coefficient_df["coefficient"].abs()
)

# Keep nonzero terms.
selected = coefficient_df[
    coefficient_df["absolute_coefficient"] > 1e-8
].copy()

# Separate individual effects from pairwise interactions.
selected["feature_type"] = np.where(
    selected["feature"].str.contains(" ", regex=False),
    "interaction",
    "individual_component"
)

selected = selected.sort_values(
    "absolute_coefficient",
    ascending=False
)

selected.to_csv(
    os.path.join(OUTPUT_DIR, "selected_effects.csv"),
    index=False
)

interactions_df = selected[
    selected["feature_type"] == "interaction"
].copy()

interactions_df.to_csv(
    os.path.join(OUTPUT_DIR, "selected_interactions.csv"),
    index=False
)

print("Best final parameters:", final_search.best_params_)

print("\nSelected individual components:",
      (selected["feature_type"] == "individual_component").sum())

print("Selected pairwise interactions:",
      len(interactions_df))

print("\nTop 30 selected interactions:")
print(
    interactions_df[
        ["feature", "coefficient", "absolute_coefficient"]
    ].head(30).to_string(index=False)
)

print("\nResults saved in:", OUTPUT_DIR)
