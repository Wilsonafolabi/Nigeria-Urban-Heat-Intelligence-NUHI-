import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "era5_pilot"
META_DIR = ROOT / "data" / "metadata"

VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
]

# Broad physical sanity bounds. These flag values for inspection;
# they do not automatically establish that a record is invalid.
BOUNDS = {
    "temperature_2m": (-20, 60),
    "relative_humidity_2m": (0, 100),
    "dew_point_2m": (-30, 50),
    "precipitation": (0, 500),
    "pressure_msl": (800, 1100),
    "cloud_cover": (0, 100),
    "wind_speed_10m": (0, 100),
    "wind_direction_10m": (0, 360),
    "shortwave_radiation": (0, 1500),
}

frames = []
metadata = []

print("=" * 75)
print("NUHI ERA5 PILOT DATA QUALITY AUDIT")
print("=" * 75)

for csv_path in sorted(RAW_DIR.glob("*.csv")):
    city = csv_path.stem.replace("_", " ").title()
    df = pd.read_csv(csv_path)

    if "time" not in df.columns:
        print(f"\nERROR: {city}: missing time column")
        continue

    df["time"] = pd.to_datetime(df["time"], errors="coerce").dt.tz_localize("Africa/Lagos")

    expected = pd.date_range(
        "2020-01-01 00:00:00",
        "2020-01-31 23:00:00",
        freq="h",
        tz="Africa/Lagos",
    )

    actual = pd.DatetimeIndex(df["time"].dropna().unique()).sort_values()
    missing_times = len(expected.difference(actual))
    duplicate_times = int(df["time"].duplicated().sum())

    print(f"\n--- {city} ---")
    print(f"Rows: {len(df)}")
    print(f"Missing timestamps: {df['time'].isna().sum()}")
    print(f"Missing expected hours: {missing_times}")
    print(f"Duplicate timestamps: {duplicate_times}")

    missing_columns = [v for v in VARIABLES if v not in df.columns]
    if missing_columns:
        print("MISSING VARIABLE COLUMNS:", missing_columns)

    for variable in VARIABLES:
        if variable not in df.columns:
            continue

        values = pd.to_numeric(df[variable], errors="coerce")
        missing = int(values.isna().sum())
        low, high = BOUNDS[variable]
        outside = int(((values < low) | (values > high)).sum())

        minimum = values.min()
        maximum = values.max()

        print(
            f"{variable:25} missing={missing:3} "
            f"min={minimum!s:>10} max={maximum!s:>10} "
            f"outside_bounds={outside}"
        )

    frames.append(df)

    metadata_path = META_DIR / f"{csv_path.stem}_metadata.json"
    if metadata_path.exists():
        info = json.loads(metadata_path.read_text(encoding="utf-8"))
        grid = info.get("returned_coordinates", {})
        metadata.append({
            "city": info.get("city"),
            "grid_latitude": grid.get("latitude"),
            "grid_longitude": grid.get("longitude"),
            "records": info.get("record_count"),
        })

print("\n" + "=" * 75)
print("GRID CELL OVERLAP AUDIT")
print("=" * 75)

if metadata:
    grid_df = pd.DataFrame(metadata)
    grid_df.to_csv(META_DIR / "grid_cell_audit.csv", index=False)

    groups = grid_df.groupby(
        ["grid_latitude", "grid_longitude"], dropna=False
    )

    for (lat, lon), group in groups:
        if len(group) > 1:
            print(
                f"SHARED GRID ({lat}, {lon}): "
                + ", ".join(group["city"].astype(str))
            )

    unique_cells = grid_df[
        ["grid_latitude", "grid_longitude"]
    ].drop_duplicates().shape[0]

    print(f"\nLocations: {len(grid_df)}")
    print(f"Unique grid cells: {unique_cells}")
    print(f"Shared-cell locations: {len(grid_df) - unique_cells}")

print("\n" + "=" * 75)
print("COMBINED DATASET CHECK")
print("=" * 75)

if frames:
    combined = pd.concat(frames, ignore_index=True)
    combined_path = ROOT / "data" / "processed" / "era5_pilot_combined.csv"
    combined_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(combined_path, index=False)

    print(f"Combined rows: {len(combined)}")
    print(f"Combined columns: {len(combined.columns)}")
    print(f"Saved: {combined_path}")

print("\nAudit complete.")

