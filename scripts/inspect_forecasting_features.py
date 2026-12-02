from pathlib import Path
import json
import pandas as pd

ROOT = Path(".")
READY = ROOT / "data" / "processed" / "forecasting_ready"
SCRIPTS = ROOT / "scripts"

print("=" * 75)
print("NUHI FORECASTING FEATURE AUDIT — SOURCE INSPECTION")
print("=" * 75)

# 1. Feature manifest
manifest_path = READY / "feature_manifest.json"

print("\n[1] FEATURE MANIFEST")
if manifest_path.exists():
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(json.dumps(manifest, indent=2, default=str))
else:
    print("MISSING:", manifest_path)

# 2. Dataset structure — training data only
train_path = READY / "train.csv"

print("\n[2] TRAINING DATASET STRUCTURE")
if train_path.exists():
    df = pd.read_csv(train_path, nrows=5)
    print("Columns:", len(df.columns))
    for col in df.columns:
        print(" ", col, "|", df[col].dtype)
else:
    print("MISSING:", train_path)

# 3. Forecasting-related scripts
print("\n[3] FORECASTING DATASET BUILD SCRIPTS")
for path in sorted(SCRIPTS.glob("*.py")):
    name = path.name.lower()
    if any(term in name for term in ("forecast", "feature", "dataset", "oni")):
        print("\n" + "=" * 75)
        print("FILE:", path)
        print("=" * 75)
        print(path.read_text(encoding="utf-8-sig"))

print("\n" + "=" * 75)
print("SOURCE INSPECTION COMPLETE")
print("=" * 75)
