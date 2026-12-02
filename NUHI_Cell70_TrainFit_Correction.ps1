$ErrorActionPreference = 'Stop'

$Project = 'C:\Users\Administrator\Desktop\Nigeria Urban Heat Intelligence project\nuhi'
$Notebook = Join-Path $Project 'notebook\NUHI_LSTM_Benchmark.ipynb'

if (!(Test-Path $Notebook)) { throw "Notebook not found: $Notebook" }

$Timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$Backup = "$Notebook.before_cell70_trainfit_$Timestamp"
Copy-Item $Notebook $Backup

$nb = Get-Content $Notebook -Raw | ConvertFrom-Json
if ($nb.cells.Count -le 70) { throw 'Notebook does not contain cell 70.' }

$code = @'
# ============================================================
# CELL 70: LSTM vs corrected LightGBM vs ensemble — TEST 2024–2025
# Reuses the notebook's already-loaded df and the exact corrected
# LightGBM feature construction. No test-fitted preprocessing.
# ============================================================

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from math import sqrt

COMP_DIR = OUTPUT_DIR
FORECASTING_DIR = COMP_DIR.parent
LGBM_MODEL_DIR = FORECASTING_DIR / "lightgbm_corrected" / "models"

TARGET_MEAN = "target_temperature_2m_mean_next_day"
TARGET_MAX = "target_temperature_2m_max_next_day"
TARGETS = [TARGET_MEAN, TARGET_MAX]

# 1. Confirm that the notebook's original data and chronological split exist.
if "df" not in globals() or "period" not in df.columns:
    raise RuntimeError("Run notebook cells 1–6 first; expected loaded df and period split.")

required = {"city_key", "date", "target_date", "period", *TARGETS}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Loaded forecasting dataframe is missing columns: {sorted(missing)}")

train_mask = df["period"].isin(["train", "early_stop"])
validation_mask = df["period"].eq("validation")
test_mask = df["period"].eq("test")

if not train_mask.any() or not validation_mask.any() or not test_mask.any():
    raise ValueError("Expected non-empty train/early_stop, validation and test periods.")

train_schema_df = df.loc[train_mask].copy()
validation_schema_df = df.loc[validation_mask].copy()
test_df = df.loc[test_mask].copy()

# 2. Reproduce scripts/train_lightgbm_corrected.py feature engineering.
def add_target_calendar_features(frame):
    result = frame.copy()
    dates = pd.to_datetime(result["target_date"], errors="raise")
    month = dates.dt.month
    day_of_year = dates.dt.day_of_year
    day_of_week = dates.dt.day_of_week
    result["target_month"] = month
    result["target_day_of_year"] = day_of_year
    result["target_day_of_week"] = day_of_week
    result["target_is_weekend"] = (day_of_week >= 5).astype("int8")
    result["target_month_sin"] = np.sin(2 * np.pi * month / 12)
    result["target_month_cos"] = np.cos(2 * np.pi * month / 12)
    result["target_day_of_year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    result["target_day_of_year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return result

train_schema_df = add_target_calendar_features(train_schema_df)
validation_schema_df = add_target_calendar_features(validation_schema_df)
test_df = add_target_calendar_features(test_df)

if "oni_c" in train_schema_df.columns:
    for frame in (train_schema_df, validation_schema_df, test_df):
        frame["oni_available"] = frame["oni_c"].notna().astype("int8")

excluded = {
    "date", "target_date", TARGET_MEAN, TARGET_MAX,
    "oni_c_initial_release_proxy", "oni_initial_year",
}

candidates = [
    col for col in train_schema_df.columns
    if col not in excluded and col in validation_schema_df.columns and col in test_df.columns
]
if "city_key" not in candidates:
    raise ValueError("city_key is missing from the LightGBM feature candidates.")

numeric_features = [
    col for col in candidates
    if col != "city_key"
    and pd.api.types.is_numeric_dtype(train_schema_df[col])
    and pd.api.types.is_numeric_dtype(validation_schema_df[col])
]
numeric_features = [
    col for col in numeric_features
    if train_schema_df[col].nunique(dropna=True) > 1
]
feature_columns_lgb = ["city_key"] + numeric_features

# LightGBM's corrected training script uses native missing-value handling.
# Do NOT fit a median on the test set (or impute at all here).
X_train_schema = train_schema_df[feature_columns_lgb].copy()
X_validation_schema = validation_schema_df[feature_columns_lgb].copy()
X_test = test_df[feature_columns_lgb].copy()

categories = sorted(
    set(X_train_schema["city_key"].dropna().astype(str))
    | set(X_validation_schema["city_key"].dropna().astype(str))
)
for frame in (X_train_schema, X_validation_schema, X_test):
    frame["city_key"] = pd.Categorical(
        frame["city_key"].astype(str), categories=categories
    )

for col in numeric_features:
    for frame in (X_train_schema, X_validation_schema, X_test):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )

# 3. Load the exact corrected models and enforce their saved feature order.
booster_mean = lgb.Booster(model_file=str(LGBM_MODEL_DIR / "lightgbm_mean.txt"))
booster_max = lgb.Booster(model_file=str(LGBM_MODEL_DIR / "lightgbm_max.txt"))
model_features_mean = booster_mean.feature_name()
model_features_max = booster_max.feature_name()
if model_features_mean != model_features_max:
    raise ValueError("Mean and max LightGBM models have different feature schemas.")
if feature_columns_lgb != model_features_mean:
    missing_from_data = [c for c in model_features_mean if c not in feature_columns_lgb]
    extra_in_data = [c for c in feature_columns_lgb if c not in model_features_mean]
    raise ValueError(
        "Reconstructed features do not exactly match the corrected model schema. "
        f"Missing: {missing_from_data}; extra: {extra_in_data}. "
        "No predictions were generated."
    )

print("Corrected LightGBM feature schema verified:", len(model_features_mean), "features")
print("Test rows:", len(test_df), "| test period:", test_df["target_date"].min(), "to", test_df["target_date"].max())
print("Missing numeric test values passed to LightGBM native missing handling:", int(X_test[numeric_features].isna().sum().sum()))

lgbm_mean_pred = booster_mean.predict(X_test, validate_features=False)
lgbm_max_pred = booster_max.predict(X_test, validate_features=False)

# 4. Load the already-generated LSTM held-out predictions.
lstm_test_path = COMP_DIR / "lstm_test_predictions.csv"
if not lstm_test_path.exists():
    raise FileNotFoundError(f"LSTM test predictions not found: {lstm_test_path}")
lstm_test = pd.read_csv(lstm_test_path)
lstm_test["target_date"] = pd.to_datetime(lstm_test["target_date"])
test_df["target_date"] = pd.to_datetime(test_df["target_date"])
test_df["city_key"] = test_df["city_key"].astype(str).str.strip().str.lower()
lstm_test["city_key"] = lstm_test["city_key"].astype(str).str.strip().str.lower()

test_df["lightgbm_mean"] = lgbm_mean_pred
test_df["lightgbm_max"] = lgbm_max_pred

lgbm_cols = ["city_key", "target_date", "lightgbm_mean", "lightgbm_max", TARGET_MEAN, TARGET_MAX]
lstm_side = lstm_test.add_suffix("_lstm")
for key in ["city_key", "target_date"]:
    lstm_side = lstm_side.rename(columns={key + "_lstm": key})

if lstm_side.duplicated(["city_key", "target_date"]).any():
    raise ValueError("Duplicate city/date keys in LSTM test predictions.")
if test_df.duplicated(["city_key", "target_date"]).any():
    raise ValueError("Duplicate city/date keys in held-out source dataframe.")

merged = lstm_side.merge(
    test_df[lgbm_cols], on=["city_key", "target_date"],
    how="inner", validate="one_to_one"
)
if merged.empty:
    raise ValueError("No matching LSTM and LightGBM test predictions.")

LSTM_MEAN_PRED = "target_temperature_2m_mean_next_day_predicted_lstm"
LSTM_MAX_PRED = "target_temperature_2m_max_next_day_predicted_lstm"
LSTM_MEAN_ACT = "target_temperature_2m_mean_next_day_actual_lstm"
LSTM_MAX_ACT = "target_temperature_2m_max_next_day_actual_lstm"
required_lstm = [LSTM_MEAN_PRED, LSTM_MAX_PRED, LSTM_MEAN_ACT, LSTM_MAX_ACT]
missing_lstm = [c for c in required_lstm if c not in merged.columns]
if missing_lstm:
    raise ValueError(f"Missing expected LSTM prediction columns: {missing_lstm}")

if merged[[LSTM_MEAN_ACT, LSTM_MAX_ACT, TARGET_MEAN, TARGET_MAX]].isna().any().any():
    raise ValueError("Missing actual target values after prediction merge.")

# Verify the LSTM and source actuals agree on the paired evaluation rows.
for lstm_actual, source_actual in [(LSTM_MEAN_ACT, TARGET_MEAN), (LSTM_MAX_ACT, TARGET_MAX)]:
    delta = np.abs(merged[lstm_actual].to_numpy(dtype=float) - merged[source_actual].to_numpy(dtype=float))
    if not np.allclose(delta, 0.0, atol=1e-6, rtol=0):
        raise ValueError(f"LSTM actual values disagree with source dataframe: {lstm_actual}.")

# 5. Score LSTM, LightGBM and equal-weight ensemble on identical paired rows.
merged["mean_ensemble"] = (merged[LSTM_MEAN_PRED] + merged["lightgbm_mean"]) / 2
merged["max_ensemble"] = (merged[LSTM_MAX_PRED] + merged["lightgbm_max"]) / 2

def score(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = sqrt(mean_squared_error(y_true, y_pred))
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = np.nan if denominator == 0 else 1 - np.sum((y_true - y_pred) ** 2) / denominator
    bias = np.mean(y_pred - y_true)
    return mae, rmse, r2, bias

results = []
for label, lstm_col, lgbm_col, ensemble_col, actual_col in [
    ("Mean temp", LSTM_MEAN_PRED, "lightgbm_mean", "mean_ensemble", LSTM_MEAN_ACT),
    ("Max temp", LSTM_MAX_PRED, "lightgbm_max", "max_ensemble", LSTM_MAX_ACT),
]:
    row = {"target": label, "n_observations": len(merged)}
    for name, col in [("LSTM", lstm_col), ("LightGBM", lgbm_col), ("Ensemble", ensemble_col)]:
        mae, rmse, r2, bias = score(merged[actual_col], merged[col])
        row[f"{name}_MAE"] = round(mae, 6)
        row[f"{name}_RMSE"] = round(rmse, 6)
        row[f"{name}_R2"] = round(r2, 6)
        row[f"{name}_Bias"] = round(bias, 6)
    results.append(row)

results_df = pd.DataFrame(results)
display(results_df)
print("\nTRAINING-PROTOCOL-CONSISTENT TEST RESULTS (2024–2025)")
print(results_df.to_string(index=False))

# 6. Save to new filenames. Existing outputs remain unchanged.
comp_out = COMP_DIR / "lstm_vs_lightgbm_vs_ensemble_test_trainfit.csv"
pred_out = COMP_DIR / "lstm_lightgbm_ensemble_test_predictions_trainfit.csv"
results_df.to_csv(comp_out, index=False)
merged.to_csv(pred_out, index=False)
print("\nSaved corrected comparison:", comp_out)
print("Saved paired predictions:", pred_out)
print("Original comparison files were not overwritten.")
'@

$lines = $code -split "`r?`n"
$nb.cells[70].source = @($lines | ForEach-Object { "$_`n" })
$nb.cells[70].outputs = @()
$nb.cells[70].execution_count = $null

$json = $nb | ConvertTo-Json -Depth 100
[System.IO.File]::WriteAllText($Notebook, $json, [System.Text.UTF8Encoding]::new($false))

Write-Host "CELL 70 PATCHED SUCCESSFULLY"
Write-Host "Notebook: $Notebook"
Write-Host "Backup:   $Backup"
Write-Host "Cell 70 now reuses df/period, mirrors corrected LightGBM feature engineering, preserves native missing-value handling, and writes new output files."
