from pathlib import Path
import json
import pandas as pd

ROOT = Path(".")
READY = ROOT / "data" / "processed" / "forecasting_ready"
ONI_DIR = ROOT / "data" / "processed" / "era5_daily_2010_2025_oni"
SCRIPTS = ROOT / "scripts"

print("=" * 75)
print("NUHI — ONI AND FEATURE AVAILABILITY AUDIT")
print("=" * 75)

# 1. Feature manifest
manifest_path = READY / "feature_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

features = manifest["features"]

print("\n[1] ONI FEATURES INCLUDED IN MODEL")
oni_features = [c for c in features if "oni" in c.lower()]
print(json.dumps(oni_features, indent=2))

print("\n[2] OTHER DATE/AVAILABILITY FEATURES")
for c in features:
    if any(x in c.lower() for x in [
        "available", "release", "season", "year", "month",
        "day_of_year", "day_of_week"
    ]):
        print(c)

# 3. Inspect training data only
train_path = READY / "train.csv"
train = pd.read_csv(train_path, low_memory=False)

print("\n[3] TRAINING DATA ONI COLUMN SUMMARY")
for c in [x for x in train.columns if "oni" in x.lower()]:
    print(f"\n{c}")
    print("  dtype:", train[c].dtype)
    print("  missing:", int(train[c].isna().sum()))
    print("  unique:", int(train[c].nunique(dropna=True)))
    if pd.api.types.is_numeric_dtype(train[c]):
        print("  min:", train[c].min())
        print("  max:", train[c].max())
        print("  sample:", train[c].dropna().head(5).tolist())
    else:
        print("  sample:", train[c].dropna().head(5).tolist())

# 4. Inspect ONI alignment script
print("\n[4] ONI ALIGNMENT SOURCE CODE")
for path in sorted(SCRIPTS.glob("*oni*.py")):
    if path.name == "download_oni.py":
        continue
    print("\n" + "=" * 75)
    print("FILE:", path)
    print("=" * 75)
    print(path.read_text(encoding="utf-8-sig"))

# 5. Inspect integrated dataset's ONI columns, limited to 2010 sample.
source = ONI_DIR / "era5_daily_2010_2025_oni.csv"

print("\n[5] INTEGRATED DATASET ONI SAMPLE")
if source.exists():
    cols = pd.read_csv(source, nrows=0).columns.tolist()
    selected = [
        c for c in cols
        if c in {"date", "city_key"}
        or "oni" in c.lower()
        or "available" in c.lower()
        or "release" in c.lower()
    ]
    sample = pd.read_csv(source, usecols=selected, nrows=30)
    print("Selected columns:", selected)
    print(sample.to_string(index=False))
else:
    print("Integrated dataset not found:", source)

print("\n" + "=" * 75)
print("ONI FEATURE AUDIT INSPECTION COMPLETE")
print("=" * 75)
