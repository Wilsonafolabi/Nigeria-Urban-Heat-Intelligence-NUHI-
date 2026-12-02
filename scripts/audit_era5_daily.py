from pathlib import Path
import json
import sys

import pandas as pd


ROOT = Path.cwd()
DATA = ROOT / "data" / "processed" / "era5_daily_2010_2025"
COMBINED = DATA / "era5_daily_2010_2025.csv"
OUT = DATA / "audit"

START_YEAR = 2010
END_YEAR = 2025

EXPECTED_CITIES = 14
EXPECTED_DAYS_PER_CITY = 5844
EXPECTED_TOTAL_ROWS = EXPECTED_CITIES * EXPECTED_DAYS_PER_CITY

CORE_COLUMNS = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "precipitation_sum",
    "pressure_msl_mean",
    "cloud_cover_mean",
    "wind_speed_10m_mean",
    "wind_direction_10m_circular_mean",
    "shortwave_radiation_mean",
    "shortwave_radiation_daily_mj_m2",
]

TARGET_COLUMNS = [
    "target_temperature_2m_mean_next_day",
    "target_temperature_2m_max_next_day",
]


def main():
    if not COMBINED.exists():
        raise FileNotFoundError(
            f"Daily dataset not found: {COMBINED}\n"
            "Run scripts/build_daily_dataset.py first."
        )

    OUT.mkdir(parents=True, exist_ok=True)

    print("Loading combined daily dataset...")
    df = pd.read_csv(COMBINED, parse_dates=["date"])

    issues = []
    city_results = []

    required = [
        "city", "city_key", "date", "hourly_observations"
    ] + CORE_COLUMNS + TARGET_COLUMNS

    missing_columns = sorted(set(required) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if len(df) != EXPECTED_TOTAL_ROWS:
        issues.append(
            f"TOTAL_ROWS expected={EXPECTED_TOTAL_ROWS} actual={len(df)}"
        )

    if df["city_key"].nunique() != EXPECTED_CITIES:
        issues.append(
            f"CITY_COUNT expected={EXPECTED_CITIES} "
            f"actual={df['city_key'].nunique()}"
        )

    duplicate_count = int(df.duplicated(["city_key", "date"]).sum())
    if duplicate_count:
        issues.append(f"DUPLICATE_CITY_DATES={duplicate_count}")

    if df[CORE_COLUMNS].isna().any().any():
        missing = df[CORE_COLUMNS].isna().sum()
        missing = missing[missing > 0].to_dict()
        issues.append(f"MISSING_CORE_VALUES={missing}")

    bad_hour_days = int((df["hourly_observations"] != 24).sum())
    if bad_hour_days:
        issues.append(f"DAYS_WITH_NOT_24_HOURS={bad_hour_days}")

    # One target row per city is expected to be null: 31 Dec 2025.
    target_nulls = {}
    for column in TARGET_COLUMNS:
        null_count = int(df[column].isna().sum())
        target_nulls[column] = null_count
        if null_count != EXPECTED_CITIES:
            issues.append(
                f"{column}_NULL_COUNT expected={EXPECTED_CITIES} "
                f"actual={null_count}"
            )

    # Check next-day target alignment against the following row.
    alignment_errors = 0

    for city_key, group in df.groupby("city_key"):
        group = group.sort_values("date").reset_index(drop=True)

        expected_dates = pd.date_range(
            f"{START_YEAR}-01-01",
            f"{END_YEAR}-12-31",
            freq="D",
        )

        if len(group) != EXPECTED_DAYS_PER_CITY:
            issues.append(
                f"{city_key}_ROW_COUNT expected={EXPECTED_DAYS_PER_CITY} "
                f"actual={len(group)}"
            )

        if not pd.DatetimeIndex(group["date"]).equals(expected_dates):
            issues.append(f"{city_key}_DATE_COVERAGE_ERROR")

        expected_mean = group["temperature_2m_mean"].shift(-1)
        expected_max = group["temperature_2m_max"].shift(-1)

        mean_mismatch = (
            group[TARGET_COLUMNS[0]].notna()
            & (
                (group[TARGET_COLUMNS[0]] - expected_mean).abs() > 1e-5
            )
        )

        max_mismatch = (
            group[TARGET_COLUMNS[1]].notna()
            & (
                (group[TARGET_COLUMNS[1]] - expected_max).abs() > 1e-5
            )
        )

        alignment_errors += int(mean_mismatch.sum() + max_mismatch.sum())

        city_results.append({
            "city_key": city_key,
            "city": group["city"].iloc[0],
            "daily_rows": len(group),
            "first_date": group["date"].min().strftime("%Y-%m-%d"),
            "last_date": group["date"].max().strftime("%Y-%m-%d"),
            "days_with_24_hours": int(
                (group["hourly_observations"] == 24).sum()
            ),
            "core_missing_values": int(
                group[CORE_COLUMNS].isna().sum().sum()
            ),
            "mean_target_missing": int(
                group[TARGET_COLUMNS[0]].isna().sum()
            ),
            "max_target_missing": int(
                group[TARGET_COLUMNS[1]].isna().sum()
            ),
        })

    if alignment_errors:
        issues.append(f"NEXT_DAY_TARGET_ALIGNMENT_ERRORS={alignment_errors}")

    # Check that first-day lag values are naturally missing.
    lag_columns = [
        column for column in df.columns
        if "_lag_" in column or "_rolling_" in column
    ]

    lag_missing = {
        column: int(df[column].isna().sum())
        for column in lag_columns
        if df[column].isna().any()
    }

    city_summary = pd.DataFrame(city_results)
    city_summary.to_csv(OUT / "daily_city_audit.csv", index=False)

    result = {
        "audit_scope": f"{START_YEAR}-{END_YEAR}",
        "expected_cities": EXPECTED_CITIES,
        "actual_cities": int(df["city_key"].nunique()),
        "expected_city_days": EXPECTED_TOTAL_ROWS,
        "actual_city_days": int(len(df)),
        "expected_days_per_city": EXPECTED_DAYS_PER_CITY,
        "duplicate_city_dates": duplicate_count,
        "days_without_24_hourly_observations": bad_hour_days,
        "core_missing_values": int(df[CORE_COLUMNS].isna().sum().sum()),
        "next_day_target_null_counts": target_nulls,
        "next_day_target_alignment_errors": alignment_errors,
        "lag_and_rolling_feature_missing_counts": lag_missing,
        "columns": len(df.columns),
        "audit_passed": len(issues) == 0,
        "issues": issues,
    }

    (OUT / "daily_audit_summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    report = [
        "NUHI — DAILY ERA5 DATASET AUDIT",
        "=" * 55,
        f"Period: {START_YEAR}-{END_YEAR}",
        f"Cities: {df['city_key'].nunique()}",
        f"Expected city-days: {EXPECTED_TOTAL_ROWS:,}",
        f"Actual city-days: {len(df):,}",
        f"Columns: {len(df.columns)}",
        f"Duplicate city/date rows: {duplicate_count}",
        f"Days without 24 hours: {bad_hour_days}",
        f"Core missing values: {int(df[CORE_COLUMNS].isna().sum().sum())}",
        f"Target alignment errors: {alignment_errors}",
        "",
        "Target null counts (expected 14 per target):",
    ]

    for name, count in target_nulls.items():
        report.append(f"  {name}: {count}")

    report += ["", f"Audit passed: {result['audit_passed']}", ""]

    if issues:
        report += ["ISSUES:"] + [f"- {item}" for item in issues]
    else:
        report.append("No audit issues detected.")

    report_path = OUT / "daily_audit_report.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\n" + "\n".join(report))
    print(f"\nCity audit: {OUT / 'daily_city_audit.csv'}")
    print(f"JSON summary: {OUT / 'daily_audit_summary.json'}")
    print(f"Text report: {report_path}")

    if issues:
        raise SystemExit("\nDAILY AUDIT FAILED. Review the issues above.")

    print("\nDAILY AUDIT PASSED.")


if __name__ == "__main__":
    main()
