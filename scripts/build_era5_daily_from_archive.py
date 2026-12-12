"""Rebuild data/processed/era5_daily_2010_2025/era5_daily_2010_2025.csv.

The processed daily dataset is absent from the repository. This script
re-fetches ERA5 hourly data from the Open-Meteo archive with the original
download parameters (see scripts/reconstruct_lstm_live_scaler.py) and
aggregates it with the identical daily-engineering logic as
scripts/build_daily_dataset.py, producing the combined 2010-2025 daily
CSV (81,816 city-days) consumed by services/nuhi_api/app/feature_service.py.
Hourly responses are cached under --cache-dir (reuse the scaler
reconstruction cache when available).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from reconstruct_lstm_live_scaler import CITY_INFO, fetch_city_daily  # noqa: E402

OUT = ROOT / "data" / "processed" / "era5_daily_2010_2025" / "era5_daily_2010_2025.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "data" / "raw" / "era5_archive_cache")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--force-fetch", action="store_true")
    args = parser.parse_args()

    frames = []
    for city_key in sorted(CITY_INFO):
        print(f"[{city_key}] fetching/aggregating ERA5 hourly 2010-2025 ...", flush=True)
        daily = fetch_city_daily(city_key, "2010-01-01", "2025-12-31", args.cache_dir, force=args.force_fetch)
        name, region, lat, lon = CITY_INFO[city_key]
        daily.insert(0, "city", name)
        daily.insert(2, "region", region)
        daily.insert(3, "latitude", lat)
        daily.insert(4, "longitude", lon)
        frames.append(daily)
        print(f"[{city_key}] daily rows: {len(daily)}", flush=True)

    combined = pd.concat(frames, ignore_index=True).sort_values(["city_key", "date"]).reset_index(drop=True)
    expected = 14 * len(pd.date_range("2010-01-01", "2025-12-31", freq="D"))
    if len(combined) != expected:
        raise ValueError(f"Expected {expected} city-days, got {len(combined)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output, index=False, float_format="%.6f")
    print(f"Saved {args.output} ({len(combined):,} rows, {combined.shape[1]} columns)")


if __name__ == "__main__":
    main()
