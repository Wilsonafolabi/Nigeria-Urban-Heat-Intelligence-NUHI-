import json
import time
from pathlib import Path

import pandas as pd
import requests

# ============================================================
# NUHI ERA5 HISTORICAL DATA DOWNLOADER
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

START_YEAR = 2010
END_YEAR = 2025

TIMEZONE = "Africa/Lagos"

# Rate-limit configuration
REQUEST_DELAY = 10
MAX_ATTEMPTS = 3

RATE_LIMIT_WAIT = [180, 300]

# Directories
RAW_DIR = ROOT / "data" / "raw" / "era5_2010_2025"
META_DIR = ROOT / "data" / "metadata" / "era5_2010_2025"

RAW_DIR.mkdir(parents=True, exist_ok=True)
META_DIR.mkdir(parents=True, exist_ok=True)

# ERA5 variables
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

session = requests.Session()

session.headers.update({
    "User-Agent": "NUHI-Research-Data-Ingestion/1.0"
})


# ============================================================
# CITY CONFIGURATION
# ============================================================

def load_cities():

    summary_path = (
        ROOT / "data" / "metadata" / "pilot_download_summary.csv"
    )

    if not summary_path.exists():
        raise FileNotFoundError(
            f"Missing pilot summary: {summary_path}"
        )

    summary = pd.read_csv(summary_path)

    cities = []

    for _, row in summary.iterrows():

        name = str(row["city"]).strip()
        key = name.lower().replace(" ", "_")

        metadata_path = (
            ROOT / "data" / "metadata" /
            f"{key}_metadata.json"
        )

        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing city metadata: {metadata_path}"
            )

        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

        cities.append({
            "city": name,
            "region": row.get("region", None),
            "latitude": metadata["requested_coordinates"]["latitude"],
            "longitude": metadata["requested_coordinates"]["longitude"],
            "pilot_grid": metadata["returned_coordinates"],
        })

    return cities


# ============================================================
# EXPECTED RECORD COUNTS
# ============================================================

def expected_hours(year):

    days = 366 if pd.Timestamp(
        year, 12, 31
    ).day_of_year == 366 else 365

    return days * 24


# ============================================================
# FILE VALIDATION
# ============================================================

def validate_file(path, year):

    try:

        df = pd.read_csv(path)

        if len(df) != expected_hours(year):
            return False

        if not all(
            variable in df.columns
            for variable in VARIABLES
        ):
            return False

        timestamps = pd.to_datetime(
            df["time"],
            errors="coerce"
        )

        if timestamps.isna().any():
            return False

        if timestamps.duplicated().any():
            return False

        expected = pd.date_range(
            start=f"{year}-01-01 00:00",
            end=f"{year}-12-31 23:00",
            freq="h",
        )

        actual_strings = timestamps.dt.strftime(
            "%Y-%m-%dT%H:%M"
        ).tolist()

        expected_strings = expected.strftime(
            "%Y-%m-%dT%H:%M"
        ).tolist()

        return actual_strings == expected_strings

    except Exception:
        return False


# ============================================================
# MANIFEST MANAGEMENT
# ============================================================

MANIFEST_PATH = META_DIR / "ingestion_manifest.csv"


def load_manifest():

    records = {}

    if MANIFEST_PATH.exists():

        try:

            df = pd.read_csv(MANIFEST_PATH)

            for _, row in df.iterrows():

                key = (
                    str(row["city"]),
                    int(row["year"])
                )

                records[key] = row.to_dict()

        except Exception as exc:

            print(
                f"Warning: Could not read old manifest: {exc}"
            )

    return records


def save_manifest(records):

    if not records:
        return

    df = pd.DataFrame(list(records.values()))

    if "year" in df.columns:
        df["year"] = pd.to_numeric(
            df["year"], errors="coerce"
        )

    df = df.sort_values(
        ["city", "year"]
    )

    df.to_csv(
        MANIFEST_PATH,
        index=False
    )


def update_manifest(records, result):

    key = (
        result["city"],
        int(result["year"])
    )

    records[key] = result

    save_manifest(records)


# ============================================================
# DOWNLOAD ONE CITY-YEAR
# ============================================================

def download_year(city, year):

    city_name = city["city"]

    city_key = city_name.lower().replace(" ", "_")

    city_dir = RAW_DIR / city_key

    city_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = city_dir / f"{year}.csv"

    # Skip an existing valid file.
    if output_path.exists():

        if validate_file(output_path, year):

            return {
                "city": city_name,
                "year": year,
                "status": "SKIPPED_EXISTING",
                "records": expected_hours(year),
                "file": str(output_path.relative_to(ROOT)),
            }

        print(
            f"Existing file failed validation: "
            f"{city_name} {year}. Re-downloading."
        )

    params = {

        "latitude": city["latitude"],
        "longitude": city["longitude"],

        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",

        "hourly": ",".join(VARIABLES),

        "models": "era5",

        "timezone": TIMEZONE,

        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",

        "cell_selection": "nearest",
    }

    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:

            print(
                f"Requesting {city_name} {year} "
                f"(attempt {attempt}/{MAX_ATTEMPTS})"
            )

            response = session.get(
                BASE_URL,
                params=params,
                timeout=240,
            )

            response.raise_for_status()

            result = response.json()

            if "hourly" not in result:
                raise ValueError(
                    "API response does not contain hourly data"
                )

            hourly = result["hourly"]

            df = pd.DataFrame(hourly)

            # ------------------------------------------------
            # RECORD COUNT
            # ------------------------------------------------

            expected = expected_hours(year)

            if len(df) != expected:

                raise ValueError(
                    f"Expected {expected} records, "
                    f"received {len(df)}"
                )

            # ------------------------------------------------
            # VARIABLE VALIDATION
            # ------------------------------------------------

            missing_variables = [
                variable
                for variable in VARIABLES
                if variable not in df.columns
            ]

            if missing_variables:

                raise ValueError(
                    f"Missing variables: {missing_variables}"
                )

            # ------------------------------------------------
            # TIMESTAMP VALIDATION
            # ------------------------------------------------

            timestamps = pd.to_datetime(
                df["time"],
                errors="coerce"
            )

            if timestamps.isna().any():

                raise ValueError(
                    "Invalid timestamps detected"
                )

            if timestamps.duplicated().any():

                raise ValueError(
                    "Duplicate timestamps detected"
                )

            expected_times = pd.date_range(
                f"{year}-01-01 00:00",
                f"{year}-12-31 23:00",
                freq="h",
            )

            actual_strings = timestamps.dt.strftime(
                "%Y-%m-%dT%H:%M"
            ).tolist()

            expected_strings = expected_times.strftime(
                "%Y-%m-%dT%H:%M"
            ).tolist()

            if actual_strings != expected_strings:

                raise ValueError(
                    "Timestamp validation failed"
                )

            # ------------------------------------------------
            # TIMEZONE VALIDATION
            # ------------------------------------------------

            if result.get("timezone") != TIMEZONE:

                raise ValueError(
                    f"Unexpected timezone: "
                    f"{result.get('timezone')}"
                )

            # ------------------------------------------------
            # GRID VALIDATION
            # ------------------------------------------------

            returned_grid = {

                "latitude": result.get("latitude"),
                "longitude": result.get("longitude"),
                "elevation": result.get("elevation"),

            }

            pilot_grid = city["pilot_grid"]

            if (
                returned_grid["latitude"]
                != pilot_grid["latitude"]

                or returned_grid["longitude"]
                != pilot_grid["longitude"]
            ):

                raise ValueError(
                    f"Grid mismatch. "
                    f"Pilot={pilot_grid}, "
                    f"Current={returned_grid}"
                )

            # ------------------------------------------------
            # ADD IDENTIFIERS
            # ------------------------------------------------

            df.insert(
                0,
                "city",
                city_name
            )

            df.insert(
                1,
                "year",
                year
            )

            # ------------------------------------------------
            # SAVE CSV ATOMICALLY
            # ------------------------------------------------

            temporary_path = output_path.with_suffix(
                ".tmp"
            )

            df.to_csv(
                temporary_path,
                index=False
            )

            temporary_path.replace(
                output_path
            )

            # ------------------------------------------------
            # SAVE METADATA
            # ------------------------------------------------

            metadata = {

                "city": city_name,
                "region": city["region"],

                "year": year,

                "model": "ERA5",

                "timezone": result.get("timezone"),

                "requested_coordinates": {

                    "latitude": city["latitude"],
                    "longitude": city["longitude"],

                },

                "returned_coordinates": returned_grid,

                "variables": VARIABLES,

                "units": result.get(
                    "hourly_units", {}
                ),

                "records": len(df),

                "missing_values": {

                    variable: int(
                        df[variable].isna().sum()
                    )

                    for variable in VARIABLES

                },

                "file": str(
                    output_path.relative_to(ROOT)
                ),

                "api_url": response.url,

            }

            metadata_path = (
                META_DIR / f"{city_key}_{year}.json"
            )

            metadata_path.write_text(
                json.dumps(
                    metadata,
                    indent=2
                ),
                encoding="utf-8"
            )

            return {

                "city": city_name,
                "year": year,

                "status": "SUCCESS",

                "records": len(df),

                "missing_values": sum(
                    metadata["missing_values"].values()
                ),

                "file": str(
                    output_path.relative_to(ROOT)
                ),

            }

        # ====================================================
        # RATE LIMIT HANDLING
        # ====================================================

        except requests.exceptions.HTTPError as exc:

            status = (
                exc.response.status_code
                if exc.response is not None
                else None
            )

            if status == 429:

                if attempt == MAX_ATTEMPTS:

                    return {

                        "city": city_name,
                        "year": year,

                        "status": "RATE_LIMITED",

                        "error": str(exc),

                    }

                retry_after = (
                    exc.response.headers.get(
                        "Retry-After"
                    )
                )

                try:

                    wait_seconds = float(
                        retry_after
                    )

                except (TypeError, ValueError):

                    wait_seconds = RATE_LIMIT_WAIT[
                        min(attempt - 1,
                            len(RATE_LIMIT_WAIT) - 1)
                    ]

                print(
                    f"\nHTTP 429: API rate limit reached."
                    f"\nWaiting {wait_seconds:.0f} seconds "
                    f"before retrying.\n"
                )

                time.sleep(wait_seconds)

                continue

            if attempt == MAX_ATTEMPTS:

                return {

                    "city": city_name,
                    "year": year,

                    "status": "FAILED",

                    "error": str(exc),

                }

            wait_seconds = min(
                30 * (2 ** (attempt - 1)),
                180
            )

            print(
                f"HTTP error {status}. "
                f"Retrying in {wait_seconds} seconds."
            )

            time.sleep(wait_seconds)

        # ====================================================
        # OTHER ERRORS
        # ====================================================

        except Exception as exc:

            if attempt == MAX_ATTEMPTS:

                return {

                    "city": city_name,
                    "year": year,

                    "status": "FAILED",

                    "error": str(exc),

                }

            wait_seconds = min(
                15 * (2 ** (attempt - 1)),
                120
            )

            print(
                f"Error: {exc}. "
                f"Retrying in {wait_seconds} seconds."
            )

            time.sleep(wait_seconds)

    return {

        "city": city_name,
        "year": year,

        "status": "FAILED",

        "error": "Maximum retries exceeded",

    }


# ============================================================
# MAIN INGESTION
# ============================================================

def main():

    cities = load_cities()

    total = (
        len(cities)
        * (END_YEAR - START_YEAR + 1)
    )

    records = load_manifest()

    completed = 0

    success_count = 0
    skipped_count = 0
    failed_count = 0

    print("\n" + "=" * 70)

    print("NUHI FULL ERA5 HISTORICAL INGESTION")

    print(f"Cities: {len(cities)}")

    print(f"Years: {START_YEAR}-{END_YEAR}")

    print(f"Expected city-year combinations: {total}")

    print(f"Request delay: {REQUEST_DELAY} seconds")

    print("=" * 70 + "\n")

    try:

        for city in cities:

            for year in range(
                START_YEAR,
                END_YEAR + 1
            ):

                result = download_year(
                    city,
                    year
                )

                completed += 1

                update_manifest(
                    records,
                    result
                )

                status = result["status"]

                if status == "SUCCESS":
                    success_count += 1

                elif status == "SKIPPED_EXISTING":
                    skipped_count += 1

                else:
                    failed_count += 1

                print(
                    f"\n[{completed}/{total}] "
                    f"{city['city']} {year}: "
                    f"{status} "
                    f"{result.get('records', result.get('error', ''))}"
                )

                # Stop the entire run if rate limiting persists.
                # This avoids wasting requests across every city.
                if status == "RATE_LIMITED":

                    print("\n" + "=" * 70)

                    print("INGESTION PAUSED: API RATE LIMIT")

                    print(
                        "Successful files have been preserved."
                    )

                    print(
                        "Wait for the API cooldown, then rerun."
                    )

                    print(
                        "Existing valid files will be skipped."
                    )

                    print("=" * 70)

                    return

                # No need to delay when skipping existing files.
                if status != "SKIPPED_EXISTING":

                    time.sleep(REQUEST_DELAY)

    except KeyboardInterrupt:

        print("\n\nIngestion manually interrupted.")

        save_manifest(records)

        print(
            "Manifest saved. Existing downloads are preserved."
        )

        return

    finally:

        save_manifest(records)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    manifest = pd.DataFrame(
        list(records.values())
    )

    print("\n" + "=" * 70)

    print("NUHI INGESTION SUMMARY")

    print("=" * 70)

    if not manifest.empty:

        print(
            manifest["status"].value_counts()
        )

    print(f"\nSuccessful this run: {success_count}")

    print(f"Skipped existing: {skipped_count}")

    print(f"Failed this run: {failed_count}")

    print(
        f"\nManifest: {MANIFEST_PATH}"
    )

    print(
        f"Raw data: {RAW_DIR}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()

