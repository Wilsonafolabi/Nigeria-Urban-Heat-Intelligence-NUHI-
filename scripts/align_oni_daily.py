from pathlib import Path
import json

import pandas as pd

ROOT = Path("data/processed/era5_daily_2010_2025")
SOURCE = ROOT / "era5_daily_2010_2025.csv"

ONI_SOURCE = Path(
    "data/raw/enso/noaa_oni_ersstv6_2010_2025_seasonal.csv"
)

OUT = Path("data/processed/era5_daily_2010_2025_oni")
OUT.mkdir(parents=True, exist_ok=True)

SEASON_END = {
    "DJF": (2, 0),
    "JFM": (3, 0),
    "FMA": (4, 0),
    "MAM": (5, 0),
    "AMJ": (6, 0),
    "MJJ": (7, 0),
    "JJA": (8, 0),
    "JAS": (9, 0),
    "ASO": (10, 0),
    "SON": (11, 0),
    "OND": (12, 0),
    "NDJ": (1, 1),
}

if not SOURCE.exists():
    raise FileNotFoundError(f"Daily dataset not found: {SOURCE}")

if not ONI_SOURCE.exists():
    raise FileNotFoundError(f"ONI dataset not found: {ONI_SOURCE}")

daily = pd.read_csv(SOURCE)
oni = pd.read_csv(ONI_SOURCE)

if "date" not in daily.columns:
    raise ValueError(
        f"Daily dataset has no 'date' column. "
        f"Available columns: {daily.columns.tolist()}"
    )

required_oni = {"YEAR", "season", "oni_c"}
if not required_oni.issubset(oni.columns):
    raise ValueError(
        f"ONI dataset missing columns: {required_oni - set(oni.columns)}"
    )

daily["date"] = pd.to_datetime(daily["date"], errors="raise").dt.normalize()
oni["YEAR"] = pd.to_numeric(oni["YEAR"], errors="raise").astype(int)
oni["oni_c"] = pd.to_numeric(oni["oni_c"], errors="raise")
oni["season"] = oni["season"].astype(str).str.strip().str.upper()

if daily["date"].isna().any():
    raise ValueError("Daily dataset contains invalid dates.")

if oni.duplicated(["YEAR", "season"]).any():
    raise ValueError("Duplicate ONI year/season records detected.")

if not oni["season"].isin(SEASON_END).all():
    raise ValueError("Unexpected ONI season label detected.")

if oni["oni_c"].isna().any():
    raise ValueError("Missing ONI values detected.")

# Determine when each seasonal value could be used.
oni["season_end_month"] = oni["season"].map(
    lambda s: SEASON_END[s][0]
)
oni["season_end_year"] = oni["YEAR"] + oni["season"].map(
    lambda s: SEASON_END[s][1]
)

oni["season_end_date"] = pd.to_datetime({
    "year": oni["season_end_year"],
    "month": oni["season_end_month"],
    "day": 1,
}) + pd.offsets.MonthEnd(0)

# NOAA page update timing: use the 6th to avoid same-day ambiguity.
oni["initial_available_from"] = (
    oni["season_end_date"] + pd.offsets.MonthBegin(1)
).apply(lambda d: d.replace(day=6))

# Conservative proxy: allow two additional months for revisions.
oni["stable_available_from"] = (
    oni["initial_available_from"] + pd.DateOffset(months=2)
)

# Initial-release proxy.
initial = oni[
    ["initial_available_from", "oni_c", "YEAR", "season"]
].rename(columns={
    "oni_c": "oni_c_initial_release_proxy",
    "YEAR": "oni_initial_year",
    "season": "oni_initial_season",
})

# Conservative, revision-aware proxy.
stable = oni[
    ["stable_available_from", "oni_c", "YEAR", "season"]
].rename(columns={
    "oni_c": "oni_c",
    "YEAR": "oni_year",
    "season": "oni_season",
})

# Backward as-of joins ensure no future seasonal value is used.
daily = daily.sort_values("date").reset_index(drop=True)

daily = pd.merge_asof(
    daily,
    initial.sort_values("initial_available_from"),
    left_on="date",
    right_on="initial_available_from",
    direction="backward",
)

daily = pd.merge_asof(
    daily.sort_values("date"),
    stable.sort_values("stable_available_from"),
    left_on="date",
    right_on="stable_available_from",
    direction="backward",
)

daily["oni_age_days"] = (
    daily["date"] - daily["stable_available_from"]
).dt.days

daily["oni_initial_missing"] = (
    daily["oni_c_initial_release_proxy"].isna()
).astype("int8")

daily["oni_missing"] = daily["oni_c"].isna().astype("int8")

# Preserve original row count and date coverage.
if len(daily) != len(pd.read_csv(SOURCE)):
    raise RuntimeError("Row count changed during ONI alignment.")

if daily["date"].isna().any():
    raise RuntimeError("Invalid dates appeared after alignment.")

# Save the aligned combined dataset.
combined_path = OUT / "era5_daily_2010_2025_oni.csv"
daily.to_csv(combined_path, index=False)

# Also save per-city files if the combined dataset has a city identifier.
city_col = next(
    (c for c in ["city_key", "city", "city_name"] if c in daily.columns),
    None
)

if city_col:
    city_dir = OUT / "by_city"
    city_dir.mkdir(parents=True, exist_ok=True)

    for city, group in daily.groupby(city_col):
        safe_city = str(city).strip().lower().replace(" ", "_").replace("-", "_")
        group.to_csv(city_dir / f"{safe_city}.csv", index=False)

# Alignment summary.
summary = {
    "source_daily_dataset": str(SOURCE),
    "source_oni_dataset": str(ONI_SOURCE),
    "output_dataset": str(combined_path),
    "rows": len(daily),
    "date_start": str(daily["date"].min().date()),
    "date_end": str(daily["date"].max().date()),
    "city_column": city_col,
    "cities": int(daily[city_col].nunique()) if city_col else None,
    "initial_proxy_missing_rows": int(daily["oni_initial_missing"].sum()),
    "stable_proxy_missing_rows": int(daily["oni_missing"].sum()),
    "stable_proxy_missing_percentage": round(
        float(daily["oni_missing"].mean() * 100), 3
    ),
    "stable_oni_min": (
        float(daily["oni_c"].min())
        if daily["oni_c"].notna().any() else None
    ),
    "stable_oni_max": (
        float(daily["oni_c"].max())
        if daily["oni_c"].notna().any() else None
    ),
    "method": (
        "Backward as-of join using seasonal availability dates. "
        "Initial release proxy: sixth day after season end month. "
        "Stable proxy: two months after initial release proxy."
    ),
    "primary_feature": "oni_c",
    "sensitivity_feature": "oni_c_initial_release_proxy",
}

summary_path = OUT / "oni_alignment_summary.json"
summary_path.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("=" * 60)
print("NUHI — DAILY ERA5 + ONI ALIGNMENT")
print("=" * 60)
print(f"Rows: {len(daily):,}")
print(f"Date range: {summary['date_start']} to {summary['date_end']}")
print(f"City column: {city_col}")
print(f"Cities: {summary['cities']}")
print(
    "Initial proxy missing rows: "
    f"{summary['initial_proxy_missing_rows']:,}"
)
print(
    "Stable proxy missing rows: "
    f"{summary['stable_proxy_missing_rows']:,}"
)
print(
    "Stable proxy missing: "
    f"{summary['stable_proxy_missing_percentage']}%"
)
print(f"ONI range: {summary['stable_oni_min']} to {summary['stable_oni_max']}")
print(f"\nCombined output: {combined_path}")
print(f"Summary: {summary_path}")

print("\nAligned preview:")
preview_cols = [
    "date",
    "oni_c_initial_release_proxy",
    "oni_initial_season",
    "oni_c",
    "oni_season",
    "oni_age_days",
]
print(daily[preview_cols].head(12).to_string(index=False))

print("\nAlignment completed.")
