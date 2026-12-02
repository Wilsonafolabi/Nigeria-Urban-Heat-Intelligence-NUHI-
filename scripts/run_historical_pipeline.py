"""
NUHI Historical Forecasting-to-RL Pipeline Runner.

Calls the existing FastAPI endpoint. Forecasting, PPO allocation,
validation and PostgreSQL persistence remain inside the API.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from datetime import date


DEFAULT_BASE_URL = "http://127.0.0.1:8890"


def api_request(url, method="GET", payload=None, timeout=180):
    data = None

    headers = {"Accept": "application/json"}

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
            return response.status, json.loads(body) if body else {}

    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"API returned HTTP {exc.code}: {error_body}"
        ) from exc

    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not connect to API: {exc.reason}"
        ) from exc


def main():
    parser = argparse.ArgumentParser(
        description="Run the NUHI historical forecasting and PPO pipeline."
    )

    parser.add_argument(
        "--date",
        required=True,
        help="Historical observation date in YYYY-MM-DD format.",
    )

    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"NUHI API base URL (default: {DEFAULT_BASE_URL}).",
    )

    args = parser.parse_args()

    try:
        origin_date = date.fromisoformat(args.date)
    except ValueError:
        parser.error("--date must use YYYY-MM-DD format.")

    base_url = args.base_url.rstrip("/")

    print("\n" + "=" * 60)
    print("NUHI HISTORICAL PIPELINE")
    print("=" * 60)

    print(f"Origin date:   {origin_date}")
    print(f"Forecast date: {origin_date.fromordinal(origin_date.toordinal() + 1)}")
    print(f"API:           {base_url}")

    # 1. Check API readiness.
    print("\n[1/4] Checking API readiness...")

    status_code, health = api_request(
        f"{base_url}/health/ready"
    )

    if status_code != 200:
        raise RuntimeError("API readiness check failed.")

    print("API responded successfully.")

    # 2. Execute the existing historical pipeline.
    print("\n[2/4] Running forecasting and PPO allocation...")

    status_code, result = api_request(
        f"{base_url}/api/v1/pipeline/historical/daily",
        method="POST",
        payload={"origin_date": origin_date.isoformat()},
        timeout=300,
    )

    if result.get("status") != "success":
        raise RuntimeError(
            f"Pipeline did not report success: {result}"
        )

    forecasts = result.get("forecasts", [])
    allocation = result.get("allocation", {})

    if len(forecasts) != 14:
        raise RuntimeError(
            f"Expected 14 forecasts, received {len(forecasts)}."
        )

    if result.get("cities_processed") != 14:
        raise RuntimeError("API did not report 14 processed cities.")

    if allocation.get("total_units") != 7:
        raise RuntimeError(
            "PPO allocation did not satisfy the seven-unit budget."
        )

    database_run_id = result.get("database_run_id")

    if database_run_id is None:
        raise RuntimeError("API did not return a database run ID.")

    print("Forecasting completed.")
    print("PPO allocation completed.")
    print("14 cities processed.")
    print("Seven-unit allocation constraint satisfied.")

    # 3. Verify that the saved run can be retrieved.
    print("\n[3/4] Verifying PostgreSQL persistence...")

    detail_status, detail = api_request(
        f"{base_url}/api/v1/pipeline/runs/{database_run_id}"
    )

    if detail_status != 200:
        raise RuntimeError(
            "Pipeline completed, but the saved run could not be retrieved."
        )

    print(f"Saved run {database_run_id} retrieved successfully.")

    # 4. Print execution summary.
    print("\n[4/4] Pipeline summary")

    print("-" * 60)
    print(f"Database run ID: {database_run_id}")
    print(f"Origin date:     {result.get('origin_date')}")
    print(f"Forecast date:   {result.get('forecast_date')}")
    print(f"Cities:          {len(forecasts)}")
    print(f"Allocation:      {allocation.get('total_units')} units")
    print(f"Forecast models: {result.get('forecasting_models')}")
    print(f"RL model:        {result.get('allocation_model')}")
    print("Persistence:     VERIFIED")
    print("Pipeline status: SUCCESS")
    print("-" * 60)

    print("\nCity forecasts:")

    print(
        f"{'City':<20}"
        f"{'Mean (C)':>12}"
        f"{'Maximum (C)':>15}"
    )

    for item in forecasts:
        print(
            f"{item['city_key']:<20}"
            f"{item['predicted_mean']:>12.3f}"
            f"{item['predicted_max']:>15.3f}"
        )

    print("\nNUHI historical pipeline completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPIPELINE ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
