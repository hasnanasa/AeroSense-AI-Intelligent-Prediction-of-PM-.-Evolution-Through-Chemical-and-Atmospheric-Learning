
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_regression

# ==========================================
# CONFIGURATION
# ==========================================

FILE = "Casablanca_PM25_Complete_Dataset.csv"

OUTPUT = Path("COMPONENT_INTERACTIONS")
OUTPUT.mkdir(exist_ok=True)

COMPONENTS = [
    "NO", "NO2", "SO2", "NH3", "O3", "H2O2", "HNO3",
    "N2O5", "ISOP", "BENZ", "TOLU", "XYLE", "ALK4",
    "C2H6", "C3H8", "BCPI", "BCPO",
    "DST1", "DST2", "DST3", "DST4", "SALA", "SALC"
]

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(FILE)

for col in COMPONENTS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("Dataset shape:", df.shape)

# Keep rows with at least two observed components.
data = df[COMPONENTS].copy()

# ==========================================
# PEARSON CORRELATION
# ==========================================

pearson = data.corr(method="pearson")

pearson.to_csv(OUTPUT / "pearson_matrix.csv")

# ==========================================
# SPEARMAN CORRELATION
# ==========================================

spearman = data.corr(method="spearman")

spearman.to_csv(OUTPUT / "spearman_matrix.csv")

# ==========================================
# MUTUAL INFORMATION MATRIX
# ==========================================

n = len(COMPONENTS)

mi_matrix = pd.DataFrame(
    np.zeros((n, n)),
    index=COMPONENTS,
    columns=COMPONENTS
)

for i, component_x in enumerate(COMPONENTS):

    for j, component_y in enumerate(COMPONENTS):

        if i == j:
            mi_matrix.loc[component_x, component_y] = np.nan
            continue

        pair = data[[component_x, component_y]].dropna()

        if len(pair) < 30:
            mi_matrix.loc[component_x, component_y] = np.nan
            continue

        x = pair[component_x].values.reshape(-1, 1)
        y = pair[component_y].values

        if np.std(x) == 0 or np.std(y) == 0:
            mi_matrix.loc[component_x, component_y] = np.nan
            continue

        mi = mutual_info_regression(
            x,
            y,
            random_state=42,
            n_neighbors=5
        )[0]

        mi_matrix.loc[component_x, component_y] = mi

mi_matrix.to_csv(OUTPUT / "mutual_information_matrix.csv")

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\nPEARSON CORRELATION MATRIX")
print(pearson.round(3))

print("\nSPEARMAN CORRELATION MATRIX")
print(spearman.round(3))

print("\nMUTUAL INFORMATION MATRIX")
print(mi_matrix.round(4))

print("\nAnalysis completed.")
print("Results saved in:", OUTPUT.resolve())
