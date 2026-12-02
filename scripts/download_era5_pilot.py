import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2020-01-01"
END_DATE = "2020-01-31"

RAW_DIR = ROOT / "data" / "raw" / "era5_pilot"
META_DIR = ROOT / "data" / "metadata"

RAW_DIR.mkdir(parents=True, exist_ok=True)
META_DIR.mkdir(parents=True, exist_ok=True)

CITIES = [
    {"city": "Lagos", "region": "South West", "latitude": 6.5244, "longitude": 3.3792},
    {"city": "Ibadan", "region": "South West", "latitude": 7.3775, "longitude": 3.9470},
    {"city": "Abeokuta", "region": "South West", "latitude": 7.1475, "longitude": 3.3619},
    {"city": "Osogbo", "region": "South West", "latitude": 7.7827, "longitude": 4.5418},
    {"city": "Ile-Ife", "region": "South West", "latitude": 7.4824, "longitude": 4.5603},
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

def download_city(city):
    params = {
        "latitude": city["latitude"],
        "longitude": city["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(HOURLY_VARIABLES),
        "models": "era5",
        "timezone": "Africa/Lagos",
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "cell_selection": "nearest",
    }

    response = requests.get(BASE_URL, params=params, timeout=180)
    response.raise_for_status()
    result = response.json()

    hourly = result["hourly"]
    df = pd.DataFrame(hourly)
    df.insert(0, "city", city["city"])
    df.insert(1, "region", city["region"])

    filename = city["city"].lower().replace(" ", "_") + ".csv"
    output_path = RAW_DIR / filename
    df.to_csv(output_path, index=False)

    metadata = {
        "city": city["city"],
        "region": city["region"],
        "requested_coordinates": {
            "latitude": city["latitude"],
            "longitude": city["longitude"],
        },
        "returned_coordinates": {
            "latitude": result.get("latitude"),
            "longitude": result.get("longitude"),
            "elevation": result.get("elevation"),
        },
        "timezone": result.get("timezone"),
        "timezone_abbreviation": result.get("timezone_abbreviation"),
        "model_requested": "era5",
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly_variables": HOURLY_VARIABLES,
        "units": hourly.get("hourly_units", {}),
        "record_count": len(df),
        "file": str(output_path.relative_to(ROOT)),
        "api_url": response.url,
    }

    metadata_path = META_DIR / f"{city['city'].lower().replace(' ', '_')}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "city": city["city"],
        "status": "SUCCESS",
        "records": len(df),
        "grid_latitude": result.get("latitude"),
        "grid_longitude": result.get("longitude"),
        "elevation": result.get("elevation"),
        "file": str(output_path),
    }


def main():
    results = []

    print("=" * 65)
    print("NUHI - ERA5 JANUARY 2020 PILOT DATA DOWNLOAD")
    print(f"Cities: {len(CITIES)}")
    print(f"Period: {START_DATE} to {END_DATE}")
    print("=" * 65)

    for index, city in enumerate(CITIES, start=1):
        print(f"\n[{index}/{len(CITIES)}] Downloading {city['city']}...")

        try:
            result = download_city(city)
            results.append(result)
            print(f"SUCCESS: {result['records']} records")
            print(
                f"Returned grid: {result['grid_latitude']}, "
                f"{result['grid_longitude']}"
            )
        except Exception as exc:
            print(f"FAILED: {city['city']}: {exc}")
            results.append({
                "city": city["city"],
                "status": "FAILED",
                "error": str(exc),
            })

        time.sleep(1)

    summary = pd.DataFrame(results)
    summary_path = META_DIR / "pilot_download_summary.csv"
    summary.to_csv(summary_path, index=False)

    successful = sum(r["status"] == "SUCCESS" for r in results)

    print("\n" + "=" * 65)
    print(f"DOWNLOAD FINISHED: {successful}/{len(CITIES)} cities successful")
    print(f"Expected records per city: 744")
    print(f"Expected total records: {744 * len(CITIES)}")
    print(f"Summary: {summary_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()

