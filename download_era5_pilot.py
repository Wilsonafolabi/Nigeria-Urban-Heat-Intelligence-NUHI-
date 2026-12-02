
import json
import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2020-01-01"
END_DATE = "2020-01-31"

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "era5_pilot"
META_DIR = ROOT / "data" / "metadata"

RAW_DIR.mkdir(parents=True, exist_ok=True)
META_DIR.mkdir(parents=True, exist_ok=True)

CITIES = [
    {"city": "Lagos", "region": "South West", "latitude": 6.5244, "longitude": 3.3792},
    {"city": "Ibadan", "region": "South West", "latitude": 7.3775, "longitude": 3.9470},
    {"city": "Abeokuta", "region": "South West", "latitude": 7.1475, "longitude": 3.3619},
    {"city": "Enugu", "region": "South East", "latitude": 6.4584, "longitude": 7.5464},
    {"city": "Onitsha", "region": "South East", "latitude": 6.1667, "longitude": 6.7833},
    {"city": "Port Harcourt", "region": "South South", "latitude": 4.8156, "longitude": 7.0498},
    {"city": "Benin City", "region": "South South", "latitude": 6.3350, "longitude": 5.6037},
    {"city": "Abuja", "region": "North Central", "latitude": 9.0765, "longitude": 7.3986},
    {"city": "Jos", "region": "North Central", "latitude": 9.8965, "longitude": 8.8583},
    {"city": "Kano", "region": "North West", "latitude": 12.0022, "longitude": 8.5920},
    {"city": "Kaduna", "region": "North West", "latitude": 10.5105, "longitude": 7.4165},
    {"city": "Maiduguri", "region": "North East", "latitude": 11.8311, "longitude": 13.1510},
]

HOURLY_VARIABLES = [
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
session.headers.update({"User-Agent": "NUHI-Research/0.1"})


def download_city(city):
    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(HOURLY_VARIABLES),
        "models": "era5",
        "timezone": "UTC",
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "cell_selection": "nearest",
    }

    response = session.get(BASE_URL, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()

    if payload.get("error"):
        raise RuntimeError(payload.get("reason", "Unknown API error"))

    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise RuntimeError("API returned no hourly time series")

    df = pd.DataFrame(hourly)
    df.insert(0, "city", city["city"])
    df.insert(1, "region", city["region"])

    csv_path = RAW_DIR / f"{city['city'].lower().replace(' ', '_')}.csv"
    df.to_csv(csv_path, index=False)

    metadata = {
        "requested_city": city,
        "returned_latitude": payload.get("latitude"),
        "returned_longitude": payload.get("longitude"),
        "returned_elevation_m": payload.get("elevation"),
        "timezone": payload.get("timezone"),
        "utc_offset_seconds": payload.get("utc_offset_seconds"),
        "model_requested": "ERA5",
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly_variables": HOURLY_VARIABLES,
        "hourly_units": payload.get("hourly_units"),
        "records": len(df),
        "csv_file": str(csv_path.relative_to(ROOT)),
        "api_url": response.url,
    }

    metadata_path = META_DIR / (
        f"{city['city'].lower().replace(' ', '_')}_metadata.json"
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "city": city["city"],
        "records": len(df),
        "returned_latitude": payload.get("latitude"),
        "returned_longitude": payload.get("longitude"),
        "elevation_m": payload.get("elevation"),
        "file": str(csv_path),
    }


def main():
    results = []

    for index, city in enumerate(CITIES, start=1):
        print(f"\n[{index}/{len(CITIES)}] Downloading {city['city']}...")

        try:
            result = download_city(city)
            results.append(result)
            print(
                f"OK: {result['records']} hourly records | "
                f"Grid: {result['returned_latitude']}, "
                f"{result['returned_longitude']}"
            )
        except Exception as exc:
            print(f"FAILED: {city['city']}: {exc}")
            results.append({"city": city["city"], "error": str(exc)})

        time.sleep(1)

    summary = pd.DataFrame(results)
    summary_path = META_DIR / "pilot_download_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n========== DOWNLOAD SUMMARY ==========")
    print(summary.to_string(index=False))
    print(f"\nSummary saved to: {summary_path}")

    successful = sum("error" not in row for row in results)
    print(f"\nSuccessful cities: {successful}/{len(CITIES)}")


if __name__ == "__main__":
    main()
