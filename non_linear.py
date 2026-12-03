
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression
from pygam import LinearGAM, s

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_FILE = "Casablanca_PM25_Complete_Dataset.csv"

OUTPUT_DIR = "WIND_SPEED_CHEMICAL_ANALYSIS"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")

TIME_COL = "timestamp"
WIND_COL = "wind_speed"

COMPONENTS = [
    "NO", "NO2", "SO2", "NH3", "O3", "H2O2",
    "HNO3", "N2O5", "ISOP", "BENZ", "TOLU",
    "XYLE", "ALK4", "C2H6", "C3H8", "BCPI",
    "BCPO", "DST1", "DST2", "DST3", "DST4",
    "SALA", "SALC"
]

os.makedirs(PLOTS_DIR, exist_ok=True)

# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv(DATA_FILE)

required = [TIME_COL, WIND_COL] + COMPONENTS
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing dataset columns: {missing}")

df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")

for col in [WIND_COL] + COMPONENTS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=[TIME_COL, WIND_COL])
df = df.sort_values(TIME_COL).reset_index(drop=True)

print(f"Observations: {len(df):,}")
print(f"Period: {df[TIME_COL].min()} to {df[TIME_COL].max()}")

# ============================================================
# 3. ANALYZE EACH COMPONENT
# ============================================================

results = []

for component in COMPONENTS:

    print(f"\nAnalyzing {component}...")

    data = df[[WIND_COL, component]].dropna()

    # Require enough valid observations
    if len(data) < 100:
        print("Insufficient observations. Skipping.")
        continue

    wind = data[WIND_COL].values
    concentration = data[component].values

    # --------------------------------------------------------
    # Pearson correlation: linear association
    # --------------------------------------------------------

    pearson_r, pearson_p = pearsonr(wind, concentration)

    # --------------------------------------------------------
    # Spearman correlation: monotonic association
    # --------------------------------------------------------

    spearman_r, spearman_p = spearmanr(wind, concentration)

    # --------------------------------------------------------
    # Mutual information: statistical dependency
    # --------------------------------------------------------

    mi = mutual_info_regression(
        wind.reshape(-1, 1),
        concentration,
        random_state=42
    )[0]

    # --------------------------------------------------------
    # GAM: nonlinear response curve
    # --------------------------------------------------------

    X = wind.reshape(-1, 1)
    y = concentration

    gam = LinearGAM(
        s(0, n_splines=10)
    ).fit(X, y)

    x_grid = np.linspace(
        wind.min(),
        wind.max(),
        200
    ).reshape(-1, 1)

    y_pred = gam.predict(x_grid)

    # Linear fitted curve for comparison
    linear_coef = np.polyfit(wind, concentration, 1)
    linear_pred = np.polyval(linear_coef, x_grid.flatten())

    # R² for both fitted curves
    gam_r2 = gam.statistics_["pseudo_r2"]["explained_deviance"]

    linear_residuals = concentration - np.polyval(
        linear_coef, wind
    )
    linear_r2 = 1 - (
        np.sum(linear_residuals ** 2) /
        np.sum((concentration - np.mean(concentration)) ** 2)
    )

    # --------------------------------------------------------
    # Direction of association
    # --------------------------------------------------------

    if spearman_r > 0:
        direction = "Increasing"
    elif spearman_r < 0:
        direction = "Decreasing"
    else:
        direction = "No monotonic direction"

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results.append({
        "Component": component,
        "Observations": len(data),
        "Pearson_r": pearson_r,
        "Pearson_p": pearson_p,
        "Spearman_r": spearman_r,
        "Spearman_p": spearman_p,
        "Mutual_Information": mi,
        "Linear_R2": linear_r2,
        "GAM_R2": gam_r2,
        "Direction": direction
    })

    # ========================================================
    # 4. VISUALIZATION
    # ========================================================

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter + GAM curve
    axes[0].scatter(
        wind,
        concentration,
        alpha=0.12,
        s=8
    )

    axes[0].plot(
        x_grid.flatten(),
        y_pred,
        linewidth=2,
        label="Nonlinear GAM"
    )

    axes[0].set_xlabel("Wind speed")
    axes[0].set_ylabel(f"{component} concentration")
    axes[0].set_title(
        f"{component} concentration vs wind speed"
    )
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    # Compare linear and nonlinear curves
    axes[1].plot(
        x_grid.flatten(),
        linear_pred,
        label=f"Linear (R²={linear_r2:.3f})"
    )

    axes[1].plot(
        x_grid.flatten(),
        y_pred,
        label=f"GAM (R²={gam_r2:.3f})"
    )

    axes[1].set_xlabel("Wind speed")
    axes[1].set_ylabel(f"{component} concentration")
    axes[1].set_title("Linear vs nonlinear response")
    axes[1].legend()
    axes[1].grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(PLOTS_DIR, f"{component}_wind_response.png"),
        dpi=200
    )

    plt.close()

# ============================================================
# 5. SAVE SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Spearman_r",
    ascending=False
)

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "wind_speed_results.csv"),
    index=False
)

print("\n" + "=" * 65)
print("WIND SPEED – CHEMICAL COMPONENT ANALYSIS")
print("=" * 65)

print(
    results_df[
        [
            "Component",
            "Pearson_r",
            "Spearman_r",
            "Mutual_Information",
            "Linear_R2",
            "GAM_R2",
            "Direction"
        ]
    ].to_string(index=False)
)

print("\nAnalysis completed.")
print(f"Results: {OUTPUT_DIR}")
print(f"Plots: {PLOTS_DIR}")
