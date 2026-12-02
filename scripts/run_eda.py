from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# NUHI EXPLORATORY DATA ANALYSIS
# Historical ERA5 + aligned NOAA ONI | 2010-2025
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "era5_daily_2010_2025_oni" / "era5_daily_2010_2025_oni.csv"
OUT = ROOT / "reports" / "eda"
CHARTS = OUT / "charts"
TABLES = OUT / "tables"

CHARTS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2021-12-31")
VAL_START = pd.Timestamp("2022-01-01")
VAL_END = pd.Timestamp("2023-12-31")
TEST_START = pd.Timestamp("2024-01-01")
TEST_END = pd.Timestamp("2025-12-31")

EXPECTED_ROWS = 81_816
EXPECTED_CITIES = 14

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "figure.dpi": 120,
})


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(CHARTS / filename, dpi=180, bbox_inches="tight")
    plt.close()


def find_column(df, candidates, required=False, description=None):
    """Find a column using exact aliases, then conservative name matching."""
    normalised = {
        str(col).lower().replace(" ", "_"): col
        for col in df.columns
    }

    for candidate in candidates:
        key = candidate.lower().replace(" ", "_")
        if key in normalised:
            return normalised[key]

    if required:
        raise ValueError(
            f"Could not identify {description or candidates[0]}.\n"
            f"Available columns:\n{list(df.columns)}"
        )
    return None


def save_csv(df, filename):
    df.to_csv(TABLES / filename, index=False)


def describe_to_dict(series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return {}
    return {
        "count": int(s.count()),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "p25": float(s.quantile(0.25)),
        "median": float(s.median()),
        "p75": float(s.quantile(0.75)),
        "p95": float(s.quantile(0.95)),
        "max": float(s.max()),
    }


def main():
    print("=" * 65)
    print("NUHI — EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    if not INPUT.exists():
        raise FileNotFoundError(f"Integrated dataset not found: {INPUT}")

    print(f"\nReading: {INPUT}")
    df = pd.read_csv(INPUT, low_memory=False)

    # --------------------------------------------------------
    # 1. Identify and standardise key columns
    # --------------------------------------------------------
    date_col = find_column(
        df, ["date", "time", "datetime"], True, "date column"
    )
    city_col = find_column(
        df, ["city_key", "city"], True, "city column"
    )
    region_col = find_column(
        df, ["region", "geopolitical_zone", "zone"], True, "region/zone"
    )

    mean_col = find_column(
        df,
        ["temperature_2m_mean", "temperature_mean", "temp_mean"],
        True,
        "daily mean temperature",
    )
    max_col = find_column(
        df,
        ["temperature_2m_max", "temperature_max", "temp_max"],
        True,
        "daily maximum temperature",
    )

    target_mean_col = find_column(
        df,
        ["target_temperature_2m_mean_next_day"],
        True,
        "next-day mean temperature target",
    )
    target_max_col = find_column(
        df,
        ["target_temperature_2m_max_next_day"],
        True,
        "next-day maximum temperature target",
    )

    oni_col = find_column(
        df, ["oni_c", "oni", "oni_value"], False
    )

    humidity_col = find_column(
        df,
        ["relative_humidity_2m_mean", "relative_humidity_mean"],
        False,
    )
    dewpoint_col = find_column(
        df, ["dew_point_2m_mean", "dew_point_mean"], False
    )
    rain_col = find_column(
        df,
        ["precipitation_sum", "precipitation_daily_sum", "precipitation"],
        False,
    )
    wind_col = find_column(
        df, ["wind_speed_10m_mean", "wind_speed_mean"], False
    )
    radiation_col = find_column(
        df,
        [
            "shortwave_radiation_mean",
            "shortwave_radiation_daily_mean",
            "shortwave_radiation",
        ],
        False,
    )
    pressure_col = find_column(
        df, ["pressure_msl_mean", "pressure_mean"], False
    )

    detected = {
        "date": date_col,
        "city": city_col,
        "region": region_col,
        "daily_mean_temperature": mean_col,
        "daily_max_temperature": max_col,
        "next_day_mean_target": target_mean_col,
        "next_day_max_target": target_max_col,
        "ONI": oni_col,
        "humidity": humidity_col,
        "dew_point": dewpoint_col,
        "precipitation": rain_col,
        "wind_speed": wind_col,
        "shortwave_radiation": radiation_col,
        "pressure": pressure_col,
    }

    print("\nDetected columns:")
    for name, value in detected.items():
        print(f"  {name:28s}: {value}")

    with open(OUT / "detected_columns.json", "w", encoding="utf-8") as f:
        json.dump(detected, f, indent=2)

    # --------------------------------------------------------
    # 2. Clean types and basic structural checks
    # --------------------------------------------------------
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col, city_col]).copy()

    numeric_cols = [
        mean_col, max_col, target_mean_col, target_max_col,
        oni_col, humidity_col, dewpoint_col, rain_col,
        wind_col, radiation_col, pressure_col,
    ]
    for col in numeric_cols:
        if col:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values([city_col, date_col]).reset_index(drop=True)

    df["year"] = df[date_col].dt.year
    df["month"] = df[date_col].dt.month
    df["month_name"] = df[date_col].dt.month_name()
    df["season"] = df[date_col].dt.month.map({
        12: "DJF", 1: "DJF", 2: "DJF",
        3: "MAM", 4: "MAM", 5: "MAM",
        6: "JJA", 7: "JJA", 8: "JJA",
        9: "SON", 10: "SON", 11: "SON",
    })

    df["split"] = np.select(
        [
            df[date_col] <= TRAIN_END,
            df[date_col].between(VAL_START, VAL_END),
            df[date_col].between(TEST_START, TEST_END),
        ],
        ["train", "validation", "test"],
        default="outside_defined_period",
    )

    cities = sorted(df[city_col].astype(str).unique())
    zones = sorted(df[region_col].dropna().astype(str).unique())

    structural = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "city_count": int(df[city_col].nunique()),
        "cities": cities,
        "zones": zones,
        "date_start": str(df[date_col].min().date()),
        "date_end": str(df[date_col].max().date()),
        "duplicate_city_dates": int(
            df.duplicated([city_col, date_col]).sum()
        ),
        "missing_dates": int(df[date_col].isna().sum()),
    }

    if structural["rows"] != EXPECTED_ROWS:
        print(
            f"\nWARNING: Expected {EXPECTED_ROWS:,} rows; "
            f"found {structural['rows']:,}."
        )

    if structural["city_count"] != EXPECTED_CITIES:
        print(
            f"\nWARNING: Expected {EXPECTED_CITIES} cities; "
            f"found {structural['city_count']}."
        )

    if structural["duplicate_city_dates"] > 0:
        raise ValueError("Duplicate city/date rows detected. EDA stopped.")

    if oni_col is None:
        raise ValueError(
            "No ONI column was detected. Check the integrated dataset schema."
        )

    # --------------------------------------------------------
    # 3. City temperature profiles
    # --------------------------------------------------------
    city_summary = (
        df.groupby(city_col)
        .agg(
            days=(date_col, "count"),
            mean_temperature=(mean_col, "mean"),
            median_temperature=(mean_col, "median"),
            mean_daily_maximum=(max_col, "mean"),
            highest_daily_maximum=(max_col, "max"),
            minimum_daily_mean=(mean_col, "min"),
        )
        .reset_index()
        .sort_values("mean_daily_maximum", ascending=False)
    )
    save_csv(city_summary, "city_temperature_profiles.csv")

    plt.figure()
    ordered = city_summary.sort_values("mean_temperature")
    plt.barh(ordered[city_col], ordered["mean_temperature"])
    plt.xlabel("Mean daily temperature (°C)")
    plt.ylabel("City")
    plt.title("Average Daily Mean Temperature by City (2010–2025)")
    save_plot("01_city_mean_temperature.png")

    plt.figure()
    ordered = city_summary.sort_values("mean_daily_maximum")
    plt.barh(ordered[city_col], ordered["mean_daily_maximum"])
    plt.xlabel("Average daily maximum temperature (°C)")
    plt.ylabel("City")
    plt.title("Average Daily Maximum Temperature by City (2010–2025)")
    save_plot("02_city_mean_daily_maximum.png")

    # City/year trend summaries
    annual_city = (
        df.groupby([city_col, "year"])
        .agg(
            mean_temperature=(mean_col, "mean"),
            mean_daily_maximum=(max_col, "mean"),
        )
        .reset_index()
    )
    save_csv(annual_city, "annual_city_temperature.csv")

    plt.figure(figsize=(13, 7))
    for city in cities:
        subset = annual_city[annual_city[city_col].astype(str) == city]
        plt.plot(
            subset["year"], subset["mean_temperature"],
            marker="o", markersize=2, linewidth=1, label=city
        )
    plt.xlabel("Year")
    plt.ylabel("Annual mean daily temperature (°C)")
    plt.title("Annual Mean Temperature Trends Across the 14 Cities")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    save_plot("03_annual_city_temperature_trends.png")

    # --------------------------------------------------------
    # 4. Monthly and seasonal patterns
    # --------------------------------------------------------
    monthly = (
        df.groupby([city_col, "month"])
        .agg(
            mean_temperature=(mean_col, "mean"),
            mean_daily_maximum=(max_col, "mean"),
        )
        .reset_index()
    )
    save_csv(monthly, "monthly_city_temperature.csv")

    monthly_national = (
        df.groupby("month")
        .agg(
            mean_temperature=(mean_col, "mean"),
            mean_daily_maximum=(max_col, "mean"),
        )
        .reset_index()
    )
    save_csv(monthly_national, "monthly_national_temperature.csv")

    plt.figure()
    plt.plot(
        monthly_national["month"],
        monthly_national["mean_temperature"],
        marker="o", label="Daily mean"
    )
    plt.plot(
        monthly_national["month"],
        monthly_national["mean_daily_maximum"],
        marker="o", label="Daily maximum"
    )
    plt.xticks(range(1, 13))
    plt.xlabel("Month")
    plt.ylabel("Temperature (°C)")
    plt.title("National Monthly Temperature Pattern")
    plt.legend()
    save_plot("04_monthly_temperature_pattern.png")

    seasonal = (
        df.groupby([city_col, "season"], observed=False)
        .agg(
            mean_temperature=(mean_col, "mean"),
            mean_daily_maximum=(max_col, "mean"),
        )
        .reset_index()
    )
    save_csv(seasonal, "seasonal_city_temperature.csv")

    seasonal_national = (
        df.groupby("season", observed=False)
        .agg(
            mean_temperature=(mean_col, "mean"),
            mean_daily_maximum=(max_col, "mean"),
        )
        .reset_index()
    )
    save_csv(seasonal_national, "seasonal_national_temperature.csv")

    season_order = ["DJF", "MAM", "JJA", "SON"]
    plot_data = seasonal_national.set_index("season").reindex(season_order)
    plt.figure()
    plt.bar(
        plot_data.index.astype(str),
        plot_data["mean_temperature"]
    )
    plt.xlabel("Season")
    plt.ylabel("Mean daily temperature (°C)")
    plt.title("National Seasonal Temperature Pattern")
    save_plot("05_seasonal_temperature.png")

    # --------------------------------------------------------
    # 5. Geopolitical zone comparison
    # --------------------------------------------------------
    zone_summary = (
        df.groupby(region_col)
        .agg(
            city_days=(date_col, "count"),
            mean_temperature=(mean_col, "mean"),
            mean_daily_maximum=(max_col, "mean"),
            highest_daily_maximum=(max_col, "max"),
        )
        .reset_index()
        .sort_values("mean_daily_maximum", ascending=False)
    )
    save_csv(zone_summary, "geopolitical_zone_temperature.csv")

    zone_city = (
        df.groupby([region_col, city_col])
        .agg(
            mean_temperature=(mean_col, "mean"),
            mean_daily_maximum=(max_col, "mean"),
        )
        .reset_index()
    )
    save_csv(zone_city, "zone_city_temperature_comparison.csv")

    plt.figure(figsize=(10, 6))
    zone_order = zone_summary.sort_values("mean_temperature")[region_col]
    values = [
        df.loc[df[region_col] == zone, mean_col].dropna().values
        for zone in zone_order
    ]
    plt.boxplot(values, tick_labels=zone_order.astype(str), showfliers=False)
    plt.xlabel("Geopolitical zone")
    plt.ylabel("Daily mean temperature (°C)")
    plt.title("Daily Mean Temperature Distribution by Geopolitical Zone")
    save_plot("06_temperature_by_geopolitical_zone.png")

    # --------------------------------------------------------
    # 6. ENSO analysis
    # --------------------------------------------------------
    # These are exploratory daily ONI threshold groups.
    # They are NOT official NOAA episode declarations.
    df["enso_category"] = np.select(
        [df[oni_col] >= 0.5, df[oni_col] <= -0.5],
        ["El Niño threshold", "La Niña threshold"],
        default="Neutral threshold",
    )
    df.loc[df[oni_col].isna(), "enso_category"] = "ONI unavailable"

    enso_summary = (
        df.groupby("enso_category")
        .agg(
            observations=(date_col, "count"),
            mean_temperature=(mean_col, "mean"),
            mean_daily_maximum=(max_col, "mean"),
            median_daily_maximum=(max_col, "median"),
        )
        .reset_index()
    )
    save_csv(enso_summary, "enso_temperature_comparison.csv")

    enso_city = (
        df.groupby([city_col, "enso_category"])
        .agg(
            observations=(date_col, "count"),
            mean_temperature=(mean_col, "mean"),
            mean_daily_maximum=(max_col, "mean"),
        )
        .reset_index()
    )
    save_csv(enso_city, "enso_city_temperature_comparison.csv")

    enso_order = [
        "La Niña threshold", "Neutral threshold", "El Niño threshold"
    ]
    enso_plot = df.dropna(subset=[oni_col])
    groups = [
        enso_plot.loc[
            enso_plot["enso_category"] == category, max_col
        ].dropna().values
        for category in enso_order
    ]

    plt.figure(figsize=(10, 6))
    plt.boxplot(groups, tick_labels=enso_order, showfliers=False)
    plt.ylabel("Daily maximum temperature (°C)")
    plt.title("Daily Maximum Temperature Across ONI Threshold Categories")
    save_plot("07_enso_temperature_comparison.png")

    # --------------------------------------------------------
    # 7. Weather relationships and correlations
    # --------------------------------------------------------
    weather_columns = [
        mean_col, max_col, humidity_col, dewpoint_col,
        rain_col, wind_col, radiation_col, pressure_col, oni_col,
    ]
    weather_columns = list(dict.fromkeys(
        col for col in weather_columns if col is not None
    ))

    corr = df[weather_columns].corr(method="pearson")
    corr.to_csv(TABLES / "weather_correlation_matrix.csv")

    plt.figure(figsize=(11, 9))
    matrix = corr.to_numpy()
    image = plt.imshow(matrix, aspect="auto", vmin=-1, vmax=1)
    plt.colorbar(image, label="Pearson correlation")
    plt.xticks(range(len(weather_columns)), weather_columns,
               rotation=75, ha="right")
    plt.yticks(range(len(weather_columns)), weather_columns)
    plt.title("Weather Variable Pearson Correlations")
    save_plot("08_weather_correlation_heatmap.png")

    # Correlation with mean and maximum temperature
    temp_corr = corr[[mean_col, max_col]].copy()
    save_csv(
        temp_corr.reset_index().rename(columns={"index": "variable"}),
        "temperature_weather_correlations.csv",
    )

    # --------------------------------------------------------
    # 8. Distributions and outlier screening
    # --------------------------------------------------------
    distribution = []
    for col in [mean_col, max_col, target_mean_col, target_max_col]:
        stats = describe_to_dict(df[col])
        stats["variable"] = col
        distribution.append(stats)

    save_csv(pd.DataFrame(distribution), "temperature_distributions.csv")

    plt.figure()
    df[mean_col].dropna().hist(bins=50)
    plt.xlabel("Daily mean temperature (°C)")
    plt.ylabel("Number of city-days")
    plt.title("Distribution of Daily Mean Temperature")
    save_plot("09_daily_mean_temperature_distribution.png")

    plt.figure()
    df[max_col].dropna().hist(bins=50)
    plt.xlabel("Daily maximum temperature (°C)")
    plt.ylabel("Number of city-days")
    plt.title("Distribution of Daily Maximum Temperature")
    save_plot("10_daily_max_temperature_distribution.png")

    outlier_rows = []
    for city, group in df.groupby(city_col):
        values = group[max_col].dropna()
        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        flagged = group[
            group[max_col].notna()
            & ((group[max_col] < lower) | (group[max_col] > upper))
        ]

        outlier_rows.append({
            "city": city,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower_iqr_bound": lower,
            "upper_iqr_bound": upper,
            "flagged_observations": len(flagged),
            "flagged_percentage": len(flagged) / len(values) * 100,
        })

    outlier_summary = pd.DataFrame(outlier_rows)
    save_csv(outlier_summary, "city_temperature_iqr_outlier_screen.csv")

    # Save individual flagged records for investigation, not deletion.
    flagged_frames = []
    for city, group in df.groupby(city_col):
        values = group[max_col].dropna()
        if len(values) < 4:
            continue
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        flagged = group[
            group[max_col].notna()
            & (
                (group[max_col] < q1 - 1.5 * iqr)
                | (group[max_col] > q3 + 1.5 * iqr)
            )
        ].copy()
        if not flagged.empty:
            flagged["outlier_screen"] = "City-specific 1.5 x IQR"
            flagged_frames.append(flagged)

    if flagged_frames:
        pd.concat(flagged_frames).to_csv(
            TABLES / "flagged_temperature_observations.csv",
            index=False,
        )
    else:
        pd.DataFrame().to_csv(
            TABLES / "flagged_temperature_observations.csv",
            index=False,
        )

    # --------------------------------------------------------
    # 9. Next-day forecast target analysis
    # --------------------------------------------------------
    target_summary = []
    for col in [target_mean_col, target_max_col]:
        stats = describe_to_dict(df[col])
        stats["target"] = col
        target_summary.append(stats)

    save_csv(pd.DataFrame(target_summary), "next_day_target_distributions.csv")

    plt.figure()
    df[target_mean_col].dropna().hist(bins=50)
    plt.xlabel("Next-day mean temperature (°C)")
    plt.ylabel("Number of city-days")
    plt.title("Distribution of Next-Day Mean Temperature Target")
    save_plot("11_next_day_mean_target_distribution.png")

    plt.figure()
    df[target_max_col].dropna().hist(bins=50)
    plt.xlabel("Next-day maximum temperature (°C)")
    plt.ylabel("Number of city-days")
    plt.title("Distribution of Next-Day Maximum Temperature Target")
    save_plot("12_next_day_max_target_distribution.png")

    # --------------------------------------------------------
    # 10. Chronological split and training-only thresholds
    # --------------------------------------------------------
    split_summary = (
        df.groupby("split")
        .agg(
            rows=(date_col, "count"),
            first_date=(date_col, "min"),
            last_date=(date_col, "max"),
            cities=(city_col, "nunique"),
        )
        .reset_index()
    )
    save_csv(split_summary, "chronological_split_summary.csv")

    split_definition = {
        "train": ["2010-01-01", "2021-12-31"],
        "validation": ["2022-01-01", "2023-12-31"],
        "test": ["2024-01-01", "2025-12-31"],
        "method": "Chronological date-based split; no random shuffling",
        "note": "Use training data only to fit preprocessing, thresholds and models.",
    }
    with open(OUT / "chronological_split_definition.json",
              "w", encoding="utf-8") as f:
        json.dump(split_definition, f, indent=2)

    train = df[df["split"] == "train"].copy()

    heat_thresholds = (
        train.groupby(city_col)[max_col]
        .quantile(0.95)
        .reset_index(name="training_daily_max_p95_c")
    )
    heat_thresholds["threshold_source"] = "2010-2021 training period only"
    save_csv(heat_thresholds, "training_only_city_heat_thresholds.csv")

    # --------------------------------------------------------
    # 11. Data quality and missingness summary
    # --------------------------------------------------------
    missingness = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_percentage": (
            df.isna().mean().values * 100
        ),
    }).sort_values("missing_percentage", ascending=False)
    save_csv(missingness, "column_missingness.csv")

    target_missing = {
        target_mean_col: int(df[target_mean_col].isna().sum()),
        target_max_col: int(df[target_max_col].isna().sum()),
    }

    # --------------------------------------------------------
    # 12. Written report
    # --------------------------------------------------------
    report = []
    report.append("# NUHI Exploratory Data Analysis Report")
    report.append("")
    report.append("## 1. Dataset overview")
    report.append(f"- Input: `{INPUT.relative_to(ROOT)}`")
    report.append(f"- Rows: {len(df):,}")
    report.append(f"- Columns: {len(df.columns)}")
    report.append(f"- Cities: {df[city_col].nunique()}")
    report.append(f"- Geopolitical zones found: {', '.join(zones)}")
    report.append(f"- Date range: {df[date_col].min().date()} to {df[date_col].max().date()}")
    report.append(f"- Duplicate city/date rows: {structural['duplicate_city_dates']}")
    report.append("")
    report.append("## 2. City temperature profiles")
    report.append(
        "See `tables/city_temperature_profiles.csv` and charts "
        "`01_city_mean_temperature.png` and "
        "`02_city_mean_daily_maximum.png`."
    )
    report.append("")
    report.append("## 3. Seasonal and monthly patterns")
    report.append(
        "Monthly and seasonal summaries are provided in the corresponding "
        "CSV tables. Seasons are grouped as DJF, MAM, JJA and SON."
    )
    report.append("")
    report.append("## 4. Geographical comparison")
    report.append(
        "See `tables/geopolitical_zone_temperature.csv` and "
        "`tables/zone_city_temperature_comparison.csv`. "
        "Zone comparisons are descriptive and do not establish causality."
    )
    report.append("")
    report.append("## 5. ENSO comparison")
    report.append(
        "Daily ONI values were grouped using thresholds of ONI >= +0.5, "
        "ONI <= -0.5, and values between these thresholds. These are "
        "exploratory threshold categories, not official NOAA episode "
        "declarations. See the ENSO summary tables and chart."
    )
    report.append("")
    report.append("## 6. Weather relationships")
    report.append(
        "Pearson correlations are in `tables/weather_correlation_matrix.csv`. "
        "Correlation describes linear association and must not be interpreted "
        "as evidence of causation."
    )
    report.append("")
    report.append("## 7. Distributions and outlier screening")
    report.append(
        "Temperature distributions and city-specific IQR screening are saved "
        "in the tables folder. Flagged values are retained; they are not "
        "automatically treated as erroneous observations."
    )
    report.append("")
    report.append("## 8. Next-day forecast targets")
    report.append(
        f"- Missing next-day mean targets: {target_missing[target_mean_col]:,}"
    )
    report.append(
        f"- Missing next-day maximum targets: {target_missing[target_max_col]:,}"
    )
    report.append(
        "Target distributions are available in "
        "`tables/next_day_target_distributions.csv`."
    )
    report.append("")
    report.append("## 9. Chronological evaluation design")
    report.append("- Training: 2010-01-01 to 2021-12-31")
    report.append("- Validation: 2022-01-01 to 2023-12-31")
    report.append("- Test: 2024-01-01 to 2025-12-31")
    report.append(
        "No random row-level split is used. The city-specific 95th percentile "
        "daily maximum temperature thresholds were calculated using the "
        "training period only and saved in "
        "`tables/training_only_city_heat_thresholds.csv`."
    )
    report.append("")
    report.append("## 10. Important interpretation limitations")
    report.append(
        "- ERA5 is reanalysis data, not direct ground-station observation."
    )
    report.append(
        "- The spatial resolution does not support street-level temperature claims."
    )
    report.append(
        "- ENSO comparisons are descriptive and do not establish ENSO causation."
    )
    report.append(
        "- IQR outlier flags identify unusual values for review; they do not "
        "prove measurement or data errors."
    )
    report.append(
        "- The 95th percentile thresholds are statistical research thresholds, "
        "not public-health warning thresholds."
    )
    report.append(
        "- ONI alignment uses the availability proxies documented in the "
        "alignment stage; these are not exact historical real-time data vintages."
    )
    report.append("")
    report.append("## 11. Structural checks")
    report.append(f"- Expected rows: {EXPECTED_ROWS:,}")
    report.append(f"- Actual rows: {len(df):,}")
    report.append(f"- Expected cities: {EXPECTED_CITIES}")
    report.append(f"- Actual cities: {df[city_col].nunique()}")
    report.append(f"- Duplicate city/date rows: {structural['duplicate_city_dates']}")
    report.append(f"- Target missing counts: {target_missing}")
    report.append("")
    report.append("## 12. Generated outputs")
    report.append("- `charts/`: EDA visualisations")
    report.append("- `tables/`: CSV summaries and diagnostic tables")
    report.append("- `detected_columns.json`: detected dataset schema")
    report.append("- `chronological_split_definition.json`: fixed evaluation dates")

    (OUT / "eda_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )

    with open(OUT / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "dataset": structural,
            "detected_columns": detected,
            "split_rows": {
                str(row["split"]): int(row["rows"])
                for _, row in split_summary.iterrows()
            },
            "target_missing": target_missing,
            "output_directory": str(OUT),
        }, f, indent=2, default=str)

    print("\n" + "=" * 65)
    print("NUHI EDA COMPLETED")
    print("=" * 65)
    print(f"Rows analysed:       {len(df):,}")
    print(f"Cities:              {df[city_col].nunique()}")
    print(f"Date range:          {df[date_col].min().date()} to {df[date_col].max().date()}")
    print(f"Duplicate city-days:{structural['duplicate_city_dates']:>8}")
    print(f"Charts saved:        {len(list(CHARTS.glob('*.png')))}")
    print(f"Tables saved:        {len(list(TABLES.glob('*.csv')))}")
    print(f"Report:              {OUT / 'eda_report.md'}")
    print(f"Output directory:    {OUT}")
    print("\nReview the detected column names and report before modelling.")


if __name__ == "__main__":
    main()


