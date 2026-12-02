import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
RAW = ROOT / "data" / "raw" / "era5_2010_2025"
META = ROOT / "data" / "metadata" / "era5_2010_2025"
PILOT_META = ROOT / "data" / "metadata"
MANIFEST = META / "ingestion_manifest.csv"
OUT = ROOT / "data" / "processed" / "era5_2010_2025_audit"

START_YEAR = 2010
END_YEAR = 2025

CITY_KEYS = [
    "lagos", "ibadan", "abeokuta", "osogbo", "ile_ife",
    "enugu", "onitsha", "port_harcourt", "benin_city",
    "abuja", "jos", "kano", "kaduna", "maiduguri"
]

VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "pressure_msl",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation"
]

RANGES = {
    "temperature_2m": (-90, 65),
    "relative_humidity_2m": (0, 100),
    "dew_point_2m": (-100, 60),
    "precipitation": (0, 1000),
    "pressure_msl": (800, 1100),
    "cloud_cover": (0, 100),
    "wind_speed_10m": (0, 150),
    "wind_direction_10m": (0, 360),
    "shortwave_radiation": (0, 1500),
}

def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def expected_hours(year):
    return 8784 if pd.Timestamp(year=year, month=12, day=31).is_leap_year else 8760

def find_key_recursive(obj, candidates):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in candidates and isinstance(value, (int, float)):
                return float(value)
        for value in obj.values():
            result = find_key_recursive(value, candidates)
            if result is not None:
                return result
    elif isinstance(obj, list):
        for value in obj:
            result = find_key_recursive(value, candidates)
            if result is not None:
                return result
    return None

def load_json(path):
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def find_time_column(columns):
    candidates = ["time", "timestamp", "datetime", "date"]
    lookup = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    return None

def audit_file(city_key, year):
    # Match the actual hyphenated Ile-Ife storage names.
    storage_key = "ile-ife" if city_key == "ile_ife" else city_key
    path = RAW / storage_key / f"{year}.csv"
    result = {
        "city_key": city_key,
        "year": year,
        "file": str(path.relative_to(ROOT)),
        "status": "FAIL",
        "rows": 0,
        "expected_rows": expected_hours(year),
        "missing_timestamps": None,
        "duplicate_timestamps": None,
        "invalid_timestamps": None,
        "missing_variables": "",
        "missing_values": None,
        "non_numeric_values": None,
        "physical_range_violations": "",
        "grid_check": "NOT_CHECKED",
        "issues": []
    }

    if not path.exists():
        result["issues"].append("FILE_MISSING")
        return result

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        result["issues"].append(f"CSV_READ_ERROR: {exc}")
        return result

    result["rows"] = len(df)

    if len(df) != result["expected_rows"]:
        result["issues"].append(
            f"ROW_COUNT expected={result['expected_rows']} actual={len(df)}"
        )

    time_col = find_time_column(df.columns)
    if time_col is None:
        result["issues"].append("TIMESTAMP_COLUMN_MISSING")
        return result

    timestamps = pd.to_datetime(df[time_col], errors="coerce")
    invalid_count = int(timestamps.isna().sum())
    result["invalid_timestamps"] = invalid_count

    valid_timestamps = timestamps.dropna()
    result["duplicate_timestamps"] = int(valid_timestamps.duplicated().sum())

    expected = pd.date_range(
        start=f"{year}-01-01 00:00:00",
        end=f"{year}-12-31 23:00:00",
        freq="h"
    )

    actual_set = set(valid_timestamps.tolist())
    expected_set = set(expected.tolist())

    missing_count = len(expected_set - actual_set)
    unexpected_count = len(actual_set - expected_set)

    result["missing_timestamps"] = missing_count

    if invalid_count:
        result["issues"].append(f"INVALID_TIMESTAMPS={invalid_count}")
    if result["duplicate_timestamps"]:
        result["issues"].append(
            f"DUPLICATE_TIMESTAMPS={result['duplicate_timestamps']}"
        )
    if missing_count:
        result["issues"].append(f"MISSING_TIMESTAMPS={missing_count}")
    if unexpected_count:
        result["issues"].append(f"UNEXPECTED_TIMESTAMPS={unexpected_count}")

    missing_vars = [v for v in VARIABLES if v not in df.columns]
    result["missing_variables"] = ";".join(missing_vars)

    if missing_vars:
        result["issues"].append("MISSING_VARIABLES=" + ",".join(missing_vars))

    total_missing = 0
    total_non_numeric = 0
    range_issues = []

    for variable in VARIABLES:
        if variable not in df.columns:
            continue

        original = df[variable]
        numeric = pd.to_numeric(original, errors="coerce")

        missing_count_var = int(numeric.isna().sum())
        non_numeric_count = int((original.notna() & numeric.isna()).sum())

        total_missing += missing_count_var
        total_non_numeric += non_numeric_count

        low, high = RANGES[variable]
        bad = numeric.notna() & ((numeric < low) | (numeric > high))
        bad_count = int(bad.sum())

        if bad_count:
            range_issues.append(f"{variable}:{bad_count}")

    result["missing_values"] = total_missing
    result["non_numeric_values"] = total_non_numeric
    result["physical_range_violations"] = ";".join(range_issues)

    if total_missing:
        result["issues"].append(f"MISSING_VALUES={total_missing}")
    if total_non_numeric:
        result["issues"].append(f"NON_NUMERIC_VALUES={total_non_numeric}")
    if range_issues:
        result["issues"].append("RANGE_VIOLATIONS=" + ",".join(range_issues))

    # Compare returned ERA5 grid coordinates against the January 2020 pilot.
    full_meta_path = META / f"{storage_key}_{year}.json"
    pilot_meta_path = PILOT_META / f"{storage_key}_metadata.json"

    if full_meta_path.exists() and pilot_meta_path.exists():
        full_meta = load_json(full_meta_path)
        pilot_meta = load_json(pilot_meta_path)

        full_lat = find_key_recursive(full_meta, {"latitude"})
        full_lon = find_key_recursive(full_meta, {"longitude"})
        pilot_lat = find_key_recursive(pilot_meta, {"latitude"})
        pilot_lon = find_key_recursive(pilot_meta, {"longitude"})

        if None not in (full_lat, full_lon, pilot_lat, pilot_lon):
            lat_ok = abs(full_lat - pilot_lat) < 0.001
            lon_ok = abs(full_lon - pilot_lon) < 0.001
            if lat_ok and lon_ok:
                result["grid_check"] = "PASS"
            else:
                result["grid_check"] = "MISMATCH"
                result["issues"].append(
                    f"GRID_MISMATCH full=({full_lat},{full_lon}) "
                    f"pilot=({pilot_lat},{pilot_lon})"
                )
        else:
            result["grid_check"] = "METADATA_COORDINATES_UNREADABLE"
            result["issues"].append("GRID_METADATA_COORDINATES_UNREADABLE")
    else:
        result["grid_check"] = "METADATA_FILE_MISSING"
        result["issues"].append("GRID_METADATA_FILE_MISSING")

    if not result["issues"]:
        result["status"] = "PASS"

    return result

def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("NUHI FULL HISTORICAL ERA5 DATASET AUDIT")
    print("=" * 72)
    print(f"Project: {ROOT}")
    print(f"Raw data: {RAW}")
    print(f"Output: {OUT}")
    print()

    if not RAW.exists():
        raise FileNotFoundError(f"Raw data directory not found: {RAW}")

    results = []
    total = len(CITY_KEYS) * (END_YEAR - START_YEAR + 1)
    counter = 0

    for city in CITY_KEYS:
        for year in range(START_YEAR, END_YEAR + 1):
            counter += 1
            result = audit_file(city, year)
            results.append(result)

            print(
                f"[{counter}/{total}] {city} {year}: "
                f"{result['status']} | rows={result['rows']} "
                f"| issues={len(result['issues'])}"
            )

    audit_df = pd.DataFrame(results)
    audit_csv = OUT / "file_audit_results.csv"
    audit_df.to_csv(audit_csv, index=False)

    # City-level summary
    city_summary = (
        audit_df.groupby("city_key")
        .agg(
            files_audited=("year", "count"),
            files_passed=("status", lambda s: int((s == "PASS").sum())),
            total_rows=("rows", "sum"),
            total_missing_values=("missing_values", "sum"),
            total_duplicate_timestamps=("duplicate_timestamps", "sum"),
            total_missing_timestamps=("missing_timestamps", "sum")
        )
        .reset_index()
    )
    city_summary.to_csv(OUT / "city_audit_summary.csv", index=False)

    # Manifest reconciliation
    manifest_summary = {
        "manifest_exists": MANIFEST.exists(),
        "manifest_rows": None,
        "manifest_duplicate_city_years": None,
        "manifest_missing_city_years": None,
        "manifest_extra_city_years": None,
        "manifest_status_counts": {}
    }

    if MANIFEST.exists():
        manifest = pd.read_csv(MANIFEST)
        manifest_summary["manifest_rows"] = len(manifest)

        lower_columns = {str(c).lower(): c for c in manifest.columns}
        city_col = next(
            (lower_columns[c] for c in ["city_key", "city", "location"] if c in lower_columns),
            None
        )
        year_col = lower_columns.get("year")
        status_col = lower_columns.get("status")

        if city_col and year_col:
            manifest["_city_norm"] = manifest[city_col].map(norm)
            manifest["_year"] = pd.to_numeric(manifest[year_col], errors="coerce")
            manifest["_key"] = list(zip(manifest["_city_norm"], manifest["_year"]))

            manifest_summary["manifest_duplicate_city_years"] = int(
                manifest["_key"].duplicated().sum()
            )

            expected_keys = {
                (norm(city), year)
                for city in CITY_KEYS
                for year in range(START_YEAR, END_YEAR + 1)
            }
            actual_keys = set(manifest["_key"].dropna().tolist())

            manifest_summary["manifest_missing_city_years"] = len(expected_keys - actual_keys)
            manifest_summary["manifest_extra_city_years"] = len(actual_keys - expected_keys)

            if status_col:
                manifest_summary["manifest_status_counts"] = {
                    str(k): int(v)
                    for k, v in manifest[status_col].fillna("BLANK").value_counts().items()
                }
        else:
            manifest_summary["manifest_error"] = (
                "Could not identify city and year columns. "
                f"Available columns: {list(manifest.columns)}"
            )
    else:
        manifest_summary["manifest_error"] = "Manifest file not found."

    # Overall totals
    passed = int((audit_df["status"] == "PASS").sum())
    failed = int((audit_df["status"] != "PASS").sum())
    total_rows = int(audit_df["rows"].sum())
    expected_rows = int(audit_df["expected_rows"].sum())

    overall = {
        "audit_scope": "2010-2025",
        "expected_cities": len(CITY_KEYS),
        "expected_city_year_files": total,
        "files_passed": passed,
        "files_failed_or_flagged": failed,
        "total_rows_found": total_rows,
        "total_rows_expected": expected_rows,
        "row_count_difference": total_rows - expected_rows,
        "manifest_reconciliation": manifest_summary,
        "audit_passed": passed == total and failed == 0
    }

    with (OUT / "overall_audit_summary.json").open("w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, default=str)

    # Human-readable report
    lines = [
        "NUHI — ERA5 HISTORICAL DATASET AUDIT",
        "=" * 55,
        f"Period: {START_YEAR}-{END_YEAR}",
        f"Cities: {len(CITY_KEYS)}",
        f"Expected city-year files: {total}",
        f"Files passed: {passed}",
        f"Files failed/flagged: {failed}",
        f"Total rows found: {total_rows:,}",
        f"Total rows expected: {expected_rows:,}",
        f"Row count difference: {total_rows - expected_rows:,}",
        "",
        "MANIFEST RECONCILIATION",
        "-" * 55,
        json.dumps(manifest_summary, indent=2, default=str),
        "",
        "FLAGGED FILES",
        "-" * 55,
    ]

    flagged = audit_df[audit_df["status"] != "PASS"]
    if flagged.empty:
        lines.append("None. All audited files passed.")
    else:
        for _, row in flagged.iterrows():
            lines.append(
                f"{row['city_key']} {row['year']}: "
                + " | ".join(row["issues"])
            )

    lines += [
        "",
        "FINAL RESULT: " + ("PASS" if overall["audit_passed"] else "REVIEW REQUIRED")
    ]

    (OUT / "audit_report.txt").write_text("\n".join(lines), encoding="utf-8")

    print()
    print("=" * 72)
    print("AUDIT SUMMARY")
    print("=" * 72)
    print(f"Files passed: {passed}/{total}")
    print(f"Files flagged: {failed}")
    print(f"Rows found: {total_rows:,}")
    print(f"Rows expected: {expected_rows:,}")
    print(f"Manifest rows: {manifest_summary['manifest_rows']}")
    print(f"Audit result: {'PASS' if overall['audit_passed'] else 'REVIEW REQUIRED'}")
    print()
    print("Reports saved:")
    print(OUT / "file_audit_results.csv")
    print(OUT / "city_audit_summary.csv")
    print(OUT / "overall_audit_summary.json")
    print(OUT / "audit_report.txt")
    print("=" * 72)

if __name__ == "__main__":
    main()
