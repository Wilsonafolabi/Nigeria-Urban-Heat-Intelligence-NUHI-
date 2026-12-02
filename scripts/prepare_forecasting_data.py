from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "data" / "processed" /
    "era5_daily_2010_2025_oni" /
    "era5_daily_2010_2025_oni.csv"
)

OUT = ROOT / "data" / "processed" / "forecasting_ready"
REPORT = ROOT / "reports" / "forecasting"

OUT.mkdir(parents=True, exist_ok=True)
REPORT.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "target_temperature_2m_mean_next_day",
    "target_temperature_2m_max_next_day",
]

REQUIRED = [
    "date",
    "city_key",
    *TARGETS,
]

if not SOURCE.exists():
    raise FileNotFoundError(f"Dataset not found: {SOURCE}")

print("Loading integrated daily dataset...")
df = pd.read_csv(SOURCE, low_memory=False)

missing_required = [c for c in REQUIRED if c not in df.columns]
if missing_required:
    raise ValueError(f"Missing required columns: {missing_required}")

df["date"] = pd.to_datetime(df["date"], errors="raise")
df["target_date"] = df["date"] + pd.Timedelta(days=1)

df = df.sort_values(["city_key", "date"]).reset_index(drop=True)

# Exclude rows without next-day targets.
df = df.dropna(subset=TARGETS).copy()

# Identify numeric predictors.
excluded = {
    "date",
    "target_date",
    "city_key",
    "region",
    *TARGETS,
    "oni_c_initial_release_proxy",
}

features = []

for col in df.columns:
    if col in excluded:
        continue

    if col.startswith("target_"):
        continue

    if col in {
        "initial_available_from",
        "stable_available_from",
        "oni_season",
        "oni_initial_season",
    }:
        continue

    if pd.api.types.is_numeric_dtype(df[col]):
        features.append(col)

if not features:
    raise ValueError("No numeric predictor columns identified.")

# Prevent accidental inclusion of non-finite values.
for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Forecast samples are assigned according to the date being predicted.
conditions = [
    df["target_date"].between(
        "2010-01-02", "2021-12-31"
    ),
    df["target_date"].between(
        "2022-01-01", "2023-12-31"
    ),
    df["target_date"].between(
        "2024-01-01", "2025-12-31"
    ),
]

choices = ["train", "validation", "test"]

df["split"] = np.select(
    conditions,
    choices,
    default="excluded",
)

# Preserve identifiers, targets and predictors.
columns = [
    "city_key",
    "region",
    "date",
    "target_date",
    "split",
    *features,
    *TARGETS,
]

columns = list(dict.fromkeys(c for c in columns if c in df.columns))
ready = df[columns].copy()

# Save the complete prepared dataset.
ready.to_csv(OUT / "forecasting_dataset.csv", index=False)

# Save individual splits.
for split in choices:
    subset = ready[ready["split"] == split].copy()
    subset.to_csv(OUT / f"{split}.csv", index=False)

# Feature manifest.
manifest = {
    "source": str(SOURCE),
    "target_definition": "Next-day city-level ERA5 2m air temperature",
    "forecast_origin": "End of date column",
    "split_definition": "Chronological split by target_date",
    "targets": TARGETS,
    "features": features,
    "excluded_columns": sorted(excluded),
    "city_count": int(ready["city_key"].nunique()),
    "cities": sorted(ready["city_key"].unique().tolist()),
    "feature_count": len(features),
    "oni_missing_values": {
        col: int(ready[col].isna().sum())
        for col in features
        if "oni" in col.lower()
    },
}

with open(OUT / "feature_manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2)

# Split audit.
audit = []

for split in choices:
    part = ready[ready["split"] == split]

    audit.append({
        "split": split,
        "rows": len(part),
        "cities": part["city_key"].nunique(),
        "origin_start": (
            str(part["date"].min().date()) if len(part) else None
        ),
        "origin_end": (
            str(part["date"].max().date()) if len(part) else None
        ),
        "target_start": (
            str(part["target_date"].min().date()) if len(part) else None
        ),
        "target_end": (
            str(part["target_date"].max().date()) if len(part) else None
        ),
        "mean_target_missing": int(
            part[TARGETS[0]].isna().sum()
        ),
        "max_target_missing": int(
            part[TARGETS[1]].isna().sum()
        ),
    })

audit_df = pd.DataFrame(audit)
audit_df.to_csv(REPORT / "forecast_split_audit.csv", index=False)

# Ensure there is no overlap between target-date periods.
assert (
    ready.loc[ready["split"] == "train", "target_date"].max()
    < ready.loc[ready["split"] == "validation", "target_date"].min()
)

assert (
    ready.loc[ready["split"] == "validation", "target_date"].max()
    < ready.loc[ready["split"] == "test", "target_date"].min()
)

assert ready.groupby(["city_key", "date"]).size().max() == 1

print("\n========== FORECASTING DATA PREPARATION ==========")
print(f"Source rows with valid targets: {len(ready):,}")
print(f"Cities: {ready['city_key'].nunique()}")
print(f"Numeric features: {len(features)}")

print("\n========== SPLIT AUDIT ==========")
print(audit_df.to_string(index=False))

print("\n========== FEATURE LIST ==========")
for feature in features:
    print(feature)

print("\n========== OUTPUTS ==========")
print(OUT)
print(REPORT / "forecast_split_audit.csv")

print("\nPreparation completed.")
