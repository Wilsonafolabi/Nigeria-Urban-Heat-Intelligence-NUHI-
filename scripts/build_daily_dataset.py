from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd


ROOT = Path.cwd()
RAW = ROOT / "data" / "raw" / "era5_2010_2025"
OUT = ROOT / "data" / "processed" / "era5_daily_2010_2025"
CITY_OUT = OUT / "by_city"

START_YEAR = 2010
END_YEAR = 2025

CITY_INFO = {
    "lagos": ("Lagos", "SW", 6.5244, 3.3792),
    "ibadan": ("Ibadan", "SW", 7.3775, 3.9470),
    "abeokuta": ("Abeokuta", "SW", 7.1475, 3.3619),
    "osogbo": ("Osogbo", "SW", 7.7827, 4.5418),
    "ile_ife": ("Ile-Ife", "SW", 7.4824, 4.5603),
    "enugu": ("Enugu", "SE", 6.4584, 7.5464),
    "onitsha": ("Onitsha", "SE", 6.1667, 6.7833),
    "port_harcourt": ("Port Harcourt", "SS", 4.8156, 7.0498),
    "benin_city": ("Benin City", "SS", 6.3350, 5.6037),
    "abuja": ("Abuja", "NC", 9.0765, 7.3986),
    "jos": ("Jos", "NC", 9.8965, 8.8583),
    "kano": ("Kano", "NW", 12.0022, 8.5920),
    "kaduna": ("Kaduna", "NW", 10.5105, 7.4165),
    "maiduguri": ("Maiduguri", "NE", 11.8311, 13.1510),
}

ALIASES = {
    "time": ["time", "timestamp", "datetime", "date"],
    "temperature_2m": ["temperature_2m", "temperature_2m_c"],
    "relative_humidity_2m": ["relative_humidity_2m"],
    "dew_point_2m": ["dew_point_2m"],
    "precipitation": ["precipitation", "precipitation_mm"],
    "pressure_msl": ["pressure_msl"],
    "cloud_cover": ["cloud_cover"],
    "wind_speed_10m": ["wind_speed_10m"],
    "wind_direction_10m": ["wind_direction_10m"],
    "shortwave_radiation": ["shortwave_radiation"],
}

REQUIRED_VARIABLES = [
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


def normalise_city_key(folder_name):
    return re.sub(r"[^a-z0-9]+", "_", folder_name.lower()).strip("_")


def resolve_columns(df, city_key, year):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    resolved = {}

    for standard_name, candidates in ALIASES.items():
        found = None
        for candidate in candidates:
            if candidate.lower() in lookup:
                found = lookup[candidate.lower()]
                break

        if found is None:
            raise ValueError(
                f"{city_key} {year}: missing required column "
                f"'{standard_name}'. Actual columns: {list(df.columns)}"
            )

        resolved[standard_name] = found

    return resolved


def load_city_hourly(city_key, folder):
    yearly_frames = []

    for year in range(START_YEAR, END_YEAR + 1):
        path = folder / f"{year}.csv"

        if not path.exists():
            raise FileNotFoundError(f"Missing expected input file: {path}")

        df = pd.read_csv(path)
        columns = resolve_columns(df, city_key, year)

        df = df.rename(
            columns={original: standard for standard, original in columns.items()}
        )

        df["time"] = pd.to_datetime(df["time"], errors="coerce")

        if df["time"].isna().any():
            raise ValueError(f"{city_key} {year}: invalid timestamps found.")

        expected_start = pd.Timestamp(f"{year}-01-01 00:00:00")
        expected_end = pd.Timestamp(f"{year + 1}-01-01 00:00:00")
        expected_times = pd.date_range(
            expected_start, expected_end, freq="h", inclusive="left"
        )

        actual_times = pd.DatetimeIndex(df["time"]).sort_values()

        if len(actual_times) != len(expected_times):
            raise ValueError(
                f"{city_key} {year}: expected {len(expected_times)} hourly "
                f"records, found {len(actual_times)}."
            )

        if actual_times.has_duplicates:
            raise ValueError(f"{city_key} {year}: duplicate timestamps found.")

        if not actual_times.equals(expected_times):
            raise ValueError(
                f"{city_key} {year}: hourly timestamps do not match "
                "the expected complete calendar year."
            )

        for variable in REQUIRED_VARIABLES:
            df[variable] = pd.to_numeric(df[variable], errors="coerce")

        if df[REQUIRED_VARIABLES].isna().any().any():
            missing = df[REQUIRED_VARIABLES].isna().sum()
            missing = missing[missing > 0].to_dict()
            raise ValueError(
                f"{city_key} {year}: missing/non-numeric values: {missing}"
            )

        yearly_frames.append(df[["time"] + REQUIRED_VARIABLES])

        print(
            f"  Loaded {year}: {len(df):,} hourly records",
            flush=True
        )

    hourly = pd.concat(yearly_frames, ignore_index=True)
    hourly = hourly.sort_values("time").reset_index(drop=True)

    if hourly["time"].duplicated().any():
        raise ValueError(f"{city_key}: duplicate timestamps across annual files.")

    expected_all = pd.date_range(
        f"{START_YEAR}-01-01 00:00:00",
        f"{END_YEAR + 1}-01-01 00:00:00",
        freq="h",
        inclusive="left",
    )

    if not pd.DatetimeIndex(hourly["time"]).equals(expected_all):
        raise ValueError(f"{city_key}: combined hourly timeline is incomplete.")

    return hourly


def aggregate_daily(hourly, city_key):
    hourly = hourly.copy()
    hourly["date"] = hourly["time"].dt.floor("D")

    # Circular statistics: ordinary arithmetic means are invalid for angles.
    radians = np.deg2rad(hourly["wind_direction_10m"])
    hourly["_wind_sin"] = np.sin(radians)
    hourly["_wind_cos"] = np.cos(radians)

    grouped = hourly.groupby("date", sort=True)

    daily = grouped.agg(
        hourly_observations=("time", "count"),

        temperature_2m_mean=("temperature_2m", "mean"),
        temperature_2m_max=("temperature_2m", "max"),
        temperature_2m_min=("temperature_2m", "min"),

        relative_humidity_2m_mean=("relative_humidity_2m", "mean"),
        relative_humidity_2m_max=("relative_humidity_2m", "max"),

        dew_point_2m_mean=("dew_point_2m", "mean"),

        precipitation_sum=("precipitation", "sum"),

        pressure_msl_mean=("pressure_msl", "mean"),

        cloud_cover_mean=("cloud_cover", "mean"),

        wind_speed_10m_mean=("wind_speed_10m", "mean"),
        wind_speed_10m_max=("wind_speed_10m", "max"),

        shortwave_radiation_mean=("shortwave_radiation", "mean"),
        shortwave_radiation_hourly_sum=("shortwave_radiation", "sum"),

        wind_sin_mean=("_wind_sin", "mean"),
        wind_cos_mean=("_wind_cos", "mean"),
    ).reset_index()

    daily["wind_direction_10m_circular_mean"] = (
        np.degrees(
            np.arctan2(daily["wind_sin_mean"], daily["wind_cos_mean"])
        ) + 360
    ) % 360

    daily = daily.drop(columns=["wind_sin_mean", "wind_cos_mean"])

    # Hourly shortwave radiation is represented as W/m².
    # Integrating hourly values gives daily energy in MJ/m².
    daily["shortwave_radiation_daily_mj_m2"] = (
        daily["shortwave_radiation_hourly_sum"] * 3600 / 1_000_000
    )

    daily = daily.drop(columns=["shortwave_radiation_hourly_sum"])

    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").reset_index(drop=True)

    # Calendar features.
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    daily["day_of_year"] = daily["date"].dt.dayofyear
    daily["day_of_week"] = daily["date"].dt.dayofweek
    daily["is_weekend"] = (daily["day_of_week"] >= 5).astype(int)

    daily["month_sin"] = np.sin(2 * np.pi * daily["month"] / 12)
    daily["month_cos"] = np.cos(2 * np.pi * daily["month"] / 12)
    daily["day_of_year_sin"] = np.sin(
        2 * np.pi * daily["day_of_year"] / 365.25
    )
    daily["day_of_year_cos"] = np.cos(
        2 * np.pi * daily["day_of_year"] / 365.25
    )

    # Next-day prediction targets.
    daily["target_temperature_2m_mean_next_day"] = (
        daily["temperature_2m_mean"].shift(-1)
    )
    daily["target_temperature_2m_max_next_day"] = (
        daily["temperature_2m_max"].shift(-1)
    )

    # Historical lags. At date t, these use only date t and earlier.
    lag_variables = [
        "temperature_2m_mean",
        "temperature_2m_max",
        "relative_humidity_2m_mean",
        "precipitation_sum",
        "wind_speed_10m_mean",
        "shortwave_radiation_mean",
    ]

    for variable in lag_variables:
        for lag in [1, 2, 3, 7, 14, 30]:
            daily[f"{variable}_lag_{lag}d"] = daily[variable].shift(lag)

    # Rolling means end at the previous day, not the prediction target day.
    rolling_variables = [
        "temperature_2m_mean",
        "temperature_2m_max",
        "relative_humidity_2m_mean",
        "precipitation_sum",
    ]

    for variable in rolling_variables:
        previous_days = daily[variable].shift(1)

        for window in [7, 14, 30]:
            daily[f"{variable}_rolling_{window}d_mean"] = (
                previous_days.rolling(window=window, min_periods=window).mean()
            )

    city_name, region, latitude, longitude = CITY_INFO[city_key]

    daily.insert(0, "city", city_name)
    daily.insert(1, "city_key", city_key)
    daily.insert(2, "region", region)
    daily.insert(3, "latitude", latitude)
    daily.insert(4, "longitude", longitude)

    return daily


def main():
    if not RAW.exists():
        raise FileNotFoundError(f"Raw data directory not found: {RAW}")

    OUT.mkdir(parents=True, exist_ok=True)
    CITY_OUT.mkdir(parents=True, exist_ok=True)

    city_folders = {
        normalise_city_key(folder.name): folder
        for folder in RAW.iterdir()
        if folder.is_dir()
    }

    missing_cities = sorted(set(CITY_INFO) - set(city_folders))
    extra_cities = sorted(set(city_folders) - set(CITY_INFO))

    if missing_cities or extra_cities:
        raise RuntimeError(
            f"City folder mismatch. Missing: {missing_cities}; "
            f"Unexpected: {extra_cities}"
        )

    all_daily = []
    city_summaries = []

    print("=" * 65)
    print("NUHI — DAILY DATASET ENGINEERING")
    print(f"Period: {START_YEAR}-{END_YEAR}")
    print(f"Cities: {len(CITY_INFO)}")
    print("=" * 65)

    for index, city_key in enumerate(CITY_INFO, start=1):
        folder = city_folders[city_key]
        city_name = CITY_INFO[city_key][0]

        print(f"\n[{index}/{len(CITY_INFO)}] Processing {city_name}")

        hourly = load_city_hourly(city_key, folder)
        daily = aggregate_daily(hourly, city_key)

        expected_days = len(
            pd.date_range(
                f"{START_YEAR}-01-01",
                f"{END_YEAR}-12-31",
                freq="D",
            )
        )

        if len(daily) != expected_days:
            raise ValueError(
                f"{city_name}: expected {expected_days} daily rows, "
                f"found {len(daily)}."
            )

        if not (daily["hourly_observations"] == 24).all():
            raise ValueError(
                f"{city_name}: one or more days do not contain 24 observations."
            )

        city_path = CITY_OUT / f"{city_key}.csv"
        daily.to_csv(city_path, index=False, float_format="%.6f")

        all_daily.append(daily)

        city_summaries.append({
            "city": city_name,
            "city_key": city_key,
            "hourly_rows": len(hourly),
            "daily_rows": len(daily),
            "first_date": daily["date"].min().strftime("%Y-%m-%d"),
            "last_date": daily["date"].max().strftime("%Y-%m-%d"),
            "days_with_24_hours": int(
                (daily["hourly_observations"] == 24).sum()
            ),
            "daily_file": str(city_path.relative_to(ROOT)),
        })

        print(
            f"  Daily rows: {len(daily):,} | "
            f"Saved: {city_path}",
            flush=True
        )

        del hourly
        del daily

    combined = pd.concat(all_daily, ignore_index=True)
    combined = combined.sort_values(
        ["city_key", "date"]
    ).reset_index(drop=True)

    combined_path = OUT / "era5_daily_2010_2025.csv"
    combined.to_csv(combined_path, index=False, float_format="%.6f")

    summary_df = pd.DataFrame(city_summaries)
    summary_path = OUT / "daily_build_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    build_info = {
        "dataset": "NUHI ERA5 Daily Dataset",
        "period": f"{START_YEAR}-{END_YEAR}",
        "cities": len(CITY_INFO),
        "expected_days_per_city": int(summary_df["daily_rows"].iloc[0]),
        "total_city_days": len(combined),
        "total_columns": len(combined.columns),
        "hourly_source_rows": int(summary_df["hourly_rows"].sum()),
        "target_columns": [
            "target_temperature_2m_mean_next_day",
            "target_temperature_2m_max_next_day",
        ],
        "target_definition": (
            "Next calendar day's ERA5 2m daily mean and maximum temperature"
        ),
        "timezone": "Africa/Lagos",
        "raw_data_modified": False,
        "combined_daily_file": str(combined_path.relative_to(ROOT)),
        "per_city_directory": str(CITY_OUT.relative_to(ROOT)),
    }

    info_path = OUT / "daily_build_summary.json"
    info_path.write_text(
        json.dumps(build_info, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("DAILY DATASET BUILD COMPLETED")
    print("=" * 65)
    print(f"Cities:                  {len(CITY_INFO)}")
    print(f"Total city-days:         {len(combined):,}")
    print(f"Columns:                 {len(combined.columns)}")
    print(f"Hourly source rows:      {int(summary_df['hourly_rows'].sum()):,}")
    print(f"Combined daily CSV:      {combined_path}")
    print(f"Per-city CSV directory:  {CITY_OUT}")
    print(f"Build summary:           {info_path}")
    print("\nNext step: run scripts/audit_era5_daily.py")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nBUILD FAILED: {exc}", file=sys.stderr)
        raise
