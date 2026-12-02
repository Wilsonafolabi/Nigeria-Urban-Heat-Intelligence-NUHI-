# ============================================================
# CELL: LSTM vs LightGBM head-to-head comparison
# Drop this cell into NUHI_LSTM_Benchmark.ipynb
# ============================================================

from pathlib import Path
import pandas as pd

# --- Paths ---
COMP_DIR = OUTPUT_DIR  # reports/forecasting/lstm_benchmark
FORECASTING_DIR = COMP_DIR.parent  # reports/forecasting

LSTM_VAL_METRICS_CSV = COMP_DIR / "lstm_validation_metrics.csv"
LSTM_TEST_METRICS_CSV = COMP_DIR / "lstm_test_metrics.csv"
LGBM_VAL_METRICS = FORECASTING_DIR / "lightgbm_corrected" / "lightgbm_validation_metrics.csv"

print("Looking for LightGBM metrics at:", LGBM_VAL_METRICS)

# --- Load LightGBM validation metrics ---
if not LGBM_VAL_METRICS.exists():
    raise FileNotFoundError(
        f"LightGBM validation metrics not found at {LGBM_VAL_METRICS}. "
        "Run 04_lightgbm_training.ipynb first (it saves "
        "reports/forecasting/lightgbm_corrected/lightgbm_validation_metrics.csv)."
    )

lgbm_val = pd.read_csv(LGBM_VAL_METRICS)
lgbm_val = lgbm_val.rename(columns={
    "MAE": "lgbm_mae",
    "RMSE": "lgbm_rmse",
    "R2": "lgbm_r2",
    "Bias": "lgbm_bias",
})

# LightGBM CSV uses short names: "mean" / "max".
# Map them to the full names used by the LSTM CSV.
target_map = {
    "mean": "target_temperature_2m_mean_next_day",
    "max": "target_temperature_2m_max_next_day",
}
lgbm_val["target"] = lgbm_val["target"].map(target_map)

# --- Load LSTM validation metrics ---
try:
    lstm_val = validation_metrics.copy()
except NameError:
    if not LSTM_VAL_METRICS_CSV.exists():
        raise FileNotFoundError(
            f"LSTM validation metrics not found at {LSTM_VAL_METRICS_CSV}. "
            "Run the metrics calculation cell in this notebook first."
        )
    lstm_val = pd.read_csv(LSTM_VAL_METRICS_CSV)

lstm_val = lstm_val.rename(columns={
    "MAE": "lstm_mae",
    "RMSE": "lstm_rmse",
    "R2": "lstm_r2",
    "Bias": "lstm_bias",
})

# --- Merge side by side on full target name ---
compare = (
    lstm_val[["target", "lstm_mae", "lstm_rmse", "lstm_r2", "lstm_bias"]]
    .merge(
        lgbm_val[["target", "lgbm_mae", "lgbm_rmse", "lgbm_r2", "lgbm_bias"]],
        on="target",
    )
)

if compare.empty:
    raise ValueError(
        "Merge produced zero rows. Target names still don't match between "
        "LSTM and LightGBM CSVs. Print lstm_val['target'] and lgbm_val['target'] "
        "to debug."
    )

# --- Declare winners ---
compare["mae_winner"] = compare.apply(
    lambda r: "LSTM" if r["lstm_mae"] < r["lgbm_mae"] else "LightGBM", axis=1
)
compare["rmse_winner"] = compare.apply(
    lambda r: "LSTM" if r["lstm_rmse"] < r["lgbm_rmse"] else "LightGBM", axis=1
)
compare["r2_winner"] = compare.apply(
    lambda r: "LSTM" if r["lstm_r2"] > r["lgbm_r2"] else "LightGBM", axis=1
)
compare["bias_winner"] = compare.apply(
    lambda r: "LSTM" if abs(r["lstm_bias"]) < abs(r["lgbm_bias"]) else "LightGBM", axis=1
)

# --- Display ---
print("=" * 70)
print("LSTM vs LightGBM — Validation (2022–2023) head-to-head")
print("=" * 70)
display(compare.round(4))

print("\nWinner summary (count of metrics won per target):")
for _, row in compare.iterrows():
    tgt = row["target"].replace("target_temperature_2m_", "").replace("_next_day", "")
    wins = {
        "LSTM": int((row[["mae_winner", "rmse_winner", "r2_winner", "bias_winner"]] == "LSTM").sum()),
        "LightGBM": int((row[["mae_winner", "rmse_winner", "r2_winner", "bias_winner"]] == "LightGBM").sum()),
    }
    print(f"  {tgt}: LSTM={wins['LSTM']} | LightGBM={wins['LightGBM']}")

# --- Save comparison ---
compare_path = COMP_DIR / "lstm_vs_lightgbm_head_to_head.csv"
compare.to_csv(compare_path, index=False)
print(f"\nSaved: {compare_path}")

# --- LSTM test metrics (LightGBM has no test set) ---
print("\n" + "=" * 70)
print("LSTM Test (2024–2025) — LightGBM did NOT access this set")
print("=" * 70)
try:
    lstm_test = test_metrics.copy()
except NameError:
    if not LSTM_TEST_METRICS_CSV.exists():
        print(f"LSTM test metrics not found at {LSTM_TEST_METRICS_CSV}.")
        lstm_test = None
    else:
        lstm_test = pd.read_csv(LSTM_TEST_METRICS_CSV)

if lstm_test is not None:
    display(lstm_test.round(4))
