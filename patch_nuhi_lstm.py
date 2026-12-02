import json
from pathlib import Path

notebook_path = Path("notebooks/NUHI_LSTM_Benchmark.ipynb")

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

new_cell_2 = """
# 2. Project paths and configuration

PROJECT_ROOT = Path.cwd()

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

FORECAST_DIR = PROCESSED_DIR / "forecasting_ready"

if not FORECAST_DIR.exists():
    raise FileNotFoundError(
        f"Forecasting-ready directory not found: {FORECAST_DIR}"
    )

# Discover the actual CSV rather than assuming its filename.
csv_files = sorted(FORECAST_DIR.glob("*.csv"))

if len(csv_files) == 0:
    raise FileNotFoundError(
        f"No CSV files found inside {FORECAST_DIR}"
    )

preferred = [
    p for p in csv_files
    if "forecast" in p.name.lower()
]

if len(preferred) == 1:
    DATA_PATH = preferred[0]
elif len(csv_files) == 1:
    DATA_PATH = csv_files[0]
else:
    raise RuntimeError(
        "Multiple CSV files found. Review these files:\\n"
        + "\\n".join(str(p) for p in csv_files)
    )

MANIFEST_PATH = FORECAST_DIR / "feature_manifest.json"

OUTPUT_DIR = (
    PROJECT_ROOT / "reports" / "forecasting" / "lstm_benchmark"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOOKBACK = 30
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.20
BATCH_SIZE = 256
MAX_EPOCHS = 80
PATIENCE = 10
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-5

print("Project:", PROJECT_ROOT)
print("Forecasting directory:", FORECAST_DIR)
print("Selected dataset:", DATA_PATH)
print("Feature manifest exists:", MANIFEST_PATH.exists())
print("Output:", OUTPUT_DIR)
"""

nb["cells"][3]["source"] = new_cell_2.strip().splitlines(True)

with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)

print("Notebook path configuration repaired.")
print("Other notebook cells preserved.")
