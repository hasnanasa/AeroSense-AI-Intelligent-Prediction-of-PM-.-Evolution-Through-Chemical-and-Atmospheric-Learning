
import os
import numpy as np
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_DIR = "PM25_WEIGHTED_INTERACTION_VISUALIZATION"

OUTPUT_FILE = os.path.join(
    INPUT_DIR,
    "PM25_COMPLETE_NUMERICAL_DESCRIPTION.txt"
)

TARGET = "PM25_RH35_GCC"
WIND = "wind_speed"

GROUPS = [
    "POM",
    "Black Carbon",
    "Sulfate",
    "Mineral Dust",
    "Sea Salt",
    "Nitrate",
    "Ammonium"
]

# ============================================================
# LOAD GENERATED FILES
# ============================================================

daily = pd.read_csv(
    os.path.join(INPUT_DIR, "daily_combined_analysis.csv"),
    index_col=0,
    parse_dates=True
)

priority = pd.read_csv(
    os.path.join(INPUT_DIR, "spearman_priority.csv")
)

weighted = pd.read_csv(
    os.path.join(INPUT_DIR, "weighted_chemical_signals.csv"),
    index_col=0,
    parse_dates=True
)

daily = daily.sort_index()
weighted = weighted.sort_index()

# ============================================================
# REPORT UTILITIES
# ============================================================

report = []

def section(title):
    report.append("\n" + "=" * 75)
    report.append(title.upper())
    report.append("=" * 75)

def add(text=""):
    report.append(str(text))

def describe_series(series, name, unit=""):
    values = series.dropna()

    if values.empty:
        add(f"{name}: No valid observations.")
        return

    add(f"\n{name}")
    add("-" * 50)
    add(f"Observations: {len(values):,}")
    add(f"Mean: {values.mean():.4f} {unit}")
    add(f"Median: {values.median():.4f} {unit}")
    add(f"Standard deviation: {values.std():.4f} {unit}")
    add(f"Minimum: {values.min():.4f} {unit}")
    add(f"Maximum: {values.max():.4f} {unit}")
    add(f"25th percentile: {values.quantile(0.25):.4f} {unit}")
    add(f"75th percentile: {values.quantile(0.75):.4f} {unit}")

    add(f"Minimum date: {values.idxmin()}")
    add(f"Maximum date: {values.idxmax()}")

# ============================================================
# 1. DATASET OVERVIEW
# ============================================================

section("1. DATASET OVERVIEW")

add(f"Start date: {daily.index.min()}")
add(f"End date: {daily.index.max()}")
add(f"Number of daily records: {len(daily):,}")

add(
    f"Number of valid PM2.5 days: "
    f"{daily[TARGET].notna().sum():,}"
)

# ============================================================
# 2. ACTUAL PM2.5 BEHAVIOR
# ============================================================

section("2. ACTUAL PM2.5 BEHAVIOR")

describe_series(
    daily[TARGET],
    "Actual PM2.5 concentration",
    "concentration units"
)

pm = daily[TARGET].dropna()

if len(pm) > 1:
    first_mean = pm.iloc[:max(1, len(pm)//4)].mean()
    last_mean = pm.iloc[-max(1, len(pm)//4):].mean()

    change = last_mean - first_mean

    add("\nLong-term comparison:")
    add(f"First-quarter mean: {first_mean:.4f}")
    add(f"Last-quarter mean: {last_mean:.4f}")
    add(f"Difference: {change:.4f}")

    if change > 0:
        add("Interpretation: PM2.5 is higher in the final quarter.")
    elif change < 0:
        add("Interpretation: PM2.5 is lower in the final quarter.")
    else:
        add("Interpretation: The two quarter means are equal.")

# ============================================================
# 3. ANNUAL PM2.5 EVOLUTION
# ============================================================

section("3. ANNUAL PM2.5 EVOLUTION")

annual_pm = daily[TARGET].resample("YE").agg(
    ["mean", "median", "std", "min", "max", "count"]
)

annual_pm.index = annual_pm.index.year

add(annual_pm.to_string())

# ============================================================
# 4. CHEMICAL GROUP SIGNALS
# ============================================================

section("4. CONTRIBUTION-WEIGHTED CHEMICAL GROUP SIGNALS")

for group in GROUPS:

    if group not in weighted.columns:
        continue

    describe_series(
        weighted[group].resample("D").mean(),
        group,
        "weighted index"
    )

# ============================================================
# 5. RELATIVE GROUP IMPORTANCE
# ============================================================

section("5. RELATIVE GROUP IMPORTANCE")

group_means = weighted[GROUPS].mean()

total = group_means.sum()

if total > 0:
    relative = (group_means / total) * 100

    for group, value in relative.sort_values(
        ascending=False
    ).items():

        add(f"{group}: {value:.2f}% of mapped weighted index")

# ============================================================
# 6. SPEARMAN PRIORITY
# ============================================================

section("6. SPEARMAN PRIORITY AND DIRECTION")

for _, row in priority.iterrows():

    component = row["Component"]
    coefficient = row["Spearman"]

    if coefficient > 0:
        direction = "Positive association"
    elif coefficient < 0:
        direction = "Negative association"
    else:
        direction = "No monotonic association"

    strength = abs(coefficient)

    if strength >= 0.70:
        level = "Strong"
    elif strength >= 0.40:
        level = "Moderate"
    elif strength >= 0.20:
        level = "Weak"
    else:
        level = "Very weak"

    add(
        f"{component:8s} | "
        f"Spearman={coefficient:+.4f} | "
        f"{level} | {direction}"
    )

# ============================================================
# 7. WIND SPEED
# ============================================================

section("7. ATMOSPHERIC INFLUENCE: WIND SPEED")

describe_series(
    daily[WIND],
    "Wind speed",
    "wind-speed units"
)

# ============================================================
# 8. PM2.5 AND WEIGHTED GROUP ASSOCIATIONS
# ============================================================

section("8. ASSOCIATION BETWEEN PM2.5 AND WEIGHTED GROUP SIGNALS")

for group in GROUPS:

    if group not in daily.columns:
        continue

    valid = daily[[TARGET, group]].dropna()

    if len(valid) < 3:
        continue

    pearson = valid[TARGET].corr(
        valid[group],
        method="pearson"
    )

    spearman = valid[TARGET].corr(
        valid[group],
        method="spearman"
    )

    add(
        f"{group:15s} | "
        f"Pearson={pearson:+.4f} | "
        f"Spearman={spearman:+.4f}"
    )

# ============================================================
# 9. PM2.5 AND WIND SPEED ASSOCIATION
# ============================================================

section("9. ASSOCIATION BETWEEN PM2.5 AND WIND SPEED")

valid = daily[[TARGET, WIND]].dropna()

if len(valid) >= 3:

    add(
        f"Pearson correlation: "
        f"{valid[TARGET].corr(valid[WIND], method='pearson'):.4f}"
    )

    add(
        f"Spearman correlation: "
        f"{valid[TARGET].corr(valid[WIND], method='spearman'):.4f}"
    )

# ============================================================
# 10. ANNUAL CHEMICAL GROUP EVOLUTION
# ============================================================

section("10. ANNUAL CHEMICAL GROUP EVOLUTION")

annual_groups = daily[GROUPS].resample("YE").mean()

annual_groups.index = annual_groups.index.year

add(annual_groups.to_string())

# ============================================================
# 11. ANNUAL WIND SPEED EVOLUTION
# ============================================================

section("11. ANNUAL WIND SPEED EVOLUTION")

annual_wind = daily[WIND].resample("YE").agg(
    ["mean", "median", "std", "min", "max"]
)

annual_wind.index = annual_wind.index.year

add(annual_wind.to_string())

# ============================================================
# 12. FINAL INTERPRETATION NOTES
# ============================================================

section("12. INTERPRETATION NOTES")

add(
    "1. Actual PM2.5 is the measured reference signal."
)

add(
    "2. Chemical group signals are normalized proxy indices "
    "weighted by estimated composition coefficients."
)

add(
    "3. Their relative percentages describe the mapped weighted "
    "index, not measured physical PM2.5 mass contributions."
)

add(
    "4. Spearman coefficients describe monotonic association "
    "and direction, not causation."
)

add(
    "5. Wind speed is an independent atmospheric input."
)

add(
    "6. Daily aggregation is used for temporal summaries; "
    "the original dataset contains hourly observations."
)

# ============================================================
# EXPORT REPORT
# ============================================================

final_report = "\n".join(report)

print(final_report)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    file.write(final_report)

print("\n" + "=" * 75)
print("NUMERICAL DESCRIPTION COMPLETED")
print("=" * 75)
print("Report saved to:", OUTPUT_FILE)
