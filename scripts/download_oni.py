from pathlib import Path
from io import StringIO
import json

import pandas as pd
import requests

URL = "https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/enso/oni/v6/"

OUT = Path("data/raw/enso")
OUT.mkdir(parents=True, exist_ok=True)

SEASONS = [
    "DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ",
    "JJA", "JAS", "ASO", "SON", "OND", "NDJ"
]

response = requests.get(
    URL,
    timeout=60,
    headers={"User-Agent": "NUHI-Research-Data-Collection/1.0"}
)
response.raise_for_status()

# Read tables without assuming a particular header structure.
tables = pd.read_html(StringIO(response.text), header=None)

records = []

for table_index, table in enumerate(tables):
    for row in table.itertuples(index=False, name=None):
        cells = [str(value).strip() for value in row]

        if len(cells) < 13:
            continue

        try:
            year = int(float(cells[0]))
        except (ValueError, TypeError):
            continue

        if not 2010 <= year <= 2025:
            continue

        try:
            values = [float(value) for value in cells[1:13]]
        except (ValueError, TypeError):
            continue

        if len(values) != 12:
            continue

        for season, value in zip(SEASONS, values):
            records.append({
                "YEAR": year,
                "season": season,
                "oni_c": value,
                "source": "NOAA_CPC_ONI_ERSSTv6",
                "source_url": URL,
            })

long = pd.DataFrame(records)

if long.empty:
    print("NOAA tables detected:", len(tables))
    for i, table in enumerate(tables):
        print(f"\nTable {i}: shape={table.shape}")
        print(table.head(5).to_string(index=False, header=False))

    raise RuntimeError(
        "No valid ONI year rows were extracted. "
        "The NOAA page structure may have changed."
    )

# Remove duplicate year/season records, if any.
long = long.drop_duplicates(
    subset=["YEAR", "season"],
    keep="last"
)

long = long.sort_values(
    ["YEAR", "season"],
    key=lambda col: col.map(
        {season: i for i, season in enumerate(SEASONS)}
    ) if col.name == "season" else col
).reset_index(drop=True)

expected = {
    (year, season)
    for year in range(2010, 2026)
    for season in SEASONS
}

actual = set(zip(long["YEAR"], long["season"]))

missing = expected - actual
extra = actual - expected

if missing or extra or len(long) != 192:
    raise RuntimeError(
        f"ONI validation failed. Records={len(long)}, "
        f"missing={len(missing)}, extra={len(extra)}. "
        f"Missing examples: {sorted(missing)[:10]}"
    )

wide = long.pivot(
    index="YEAR",
    columns="season",
    values="oni_c"
).reset_index()

wide = wide[["YEAR"] + SEASONS]
wide.columns.name = None

if wide[SEASONS].isna().any().any():
    raise RuntimeError("Missing ONI values remain in the wide dataset.")

wide_path = OUT / "noaa_oni_ersstv6_2010_2025_wide.csv"
long_path = OUT / "noaa_oni_ersstv6_2010_2025_seasonal.csv"

wide.to_csv(wide_path, index=False)
long.to_csv(long_path, index=False)

metadata = {
    "source": "NOAA Climate Prediction Center",
    "index": "Oceanic Niño Index",
    "dataset_version": "ERSSTv6",
    "period": "2010-2025",
    "annual_rows": len(wide),
    "seasonal_rows": len(long),
    "expected_seasonal_rows": 192,
    "missing_records": 0,
    "source_url": URL,
    "downloaded_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    "notes": [
        "ONI is a centred three-month running SST anomaly index.",
        "Values are seasonal, not daily observations.",
        "Historical values may be revised by NOAA.",
        "The source page identifies RONI as the official ENSO monitoring and prediction index; ONI is retained here as the selected historical research feature."
    ]
}

metadata_path = OUT / "oni_download_metadata.json"
metadata_path.write_text(
    json.dumps(metadata, indent=2),
    encoding="utf-8"
)

print("=" * 55)
print("NOAA ONI DOWNLOAD COMPLETED")
print("=" * 55)
print(f"Annual rows: {len(wide)}")
print(f"Seasonal records: {len(long)}")
print(f"Missing records: {len(missing)}")
print(f"Missing ONI values: {long['oni_c'].isna().sum()}")
print(f"Minimum ONI: {long['oni_c'].min():.2f} °C")
print(f"Maximum ONI: {long['oni_c'].max():.2f} °C")

print(f"\nWide data: {wide_path}")
print(f"Long data: {long_path}")
print(f"Metadata: {metadata_path}")

print("\n2010 ONI preview:")
print(
    long[long["YEAR"] == 2010][["YEAR", "season", "oni_c"]]
    .to_string(index=False)
)
