# NUHI Repair Final Report — updated 2026-12-12

## Previously outstanding items: completed

### 1. `lstm_live_scaler.json` created and restored

The original scalers were never persisted by `NUHI_LSTM_Benchmark.ipynb`
and the processed ERA5 training CSV is absent from the repository.
`scripts/reconstruct_lstm_live_scaler.py` refits the identical protocol —
median imputer on 2010–2019 (by target date) daily rows, StandardScaler on
flattened 30-day training sequences, Y-scaler on training targets — on ERA5
hourly data re-fetched from the Open-Meteo archive with the original
download parameters (`models=era5`, `cell_selection=nearest`,
`Africa/Lagos`, celsius/ms/mm; see `data/metadata/era5_2010_2025/*.json`).

Restored artifact: `reports/forecasting/lstm_benchmark/lstm_live_scaler.json`
(schema v2: 86 feature means/scales including standardized city dummies,
target means/scales, median imputers).

Proof of restoration (embedded in the JSON provenance): feeding the refit
LSTM checkpoint with reconstructed 2022–2023 validation sequences scaled by
the restored scaler reproduces the stored
`lstm_validation_predictions.csv` on all 10,220 rows with

- MAE vs stored predictions: **0.000057 °C (mean temp)**, **0.000072 °C (max temp)**
- Max absolute difference: **0.00047 °C**

Training-set reconstruction counts match the original experiment
(51,114 imputer rows = LightGBM summary internal-fit rows; 50,708 training
sequences; 1,521,240 flattened rows). `NUHI_LSTM_Benchmark.ipynb` now also
saves the scaler natively so future runs cannot lose it again.

Live-code bugs fixed alongside: the checkpoint's standardized outputs are
now inverse-transformed with the Y-scaler, city dummies are scaled exactly
as in training, and the Open-Meteo wind unit is pinned to `ms` (training
parity; the API default is km/h).

### 2. Complete 30-day live feature sequences supplied

Live ingestion fetches 80 days of causal hourly observations, requires at
least 62 complete 24-hour days, and now rejects non-consecutive trailing
dates. The 30-day LSTM window is validated calendar-consecutive and finite
(training-median imputation only as a guard) before inference. Verified
end-to-end: cutoff **2026-12-11** → target **2026-12-12** for all 14 cities.

### 3. 3D UI consumes the authoritative API state

`/api/simulate` now returns exactly one authoritative state per request —
`cities`, `days` (per-day predicted mean/max and allocations by city),
`metrics`, `csv`, raw/JEV-corrected/final allocations, cumulative
allocations, JEV audit, `mode`, `source_label`, `budget`, `city_cap`,
`city_order` — and no longer mixes live and historical states. Historical
modes select their real model columns (`lightgbm_mean/max`,
`*_predicted_lstm`, `mean/max_ensemble`); previously they silently fell
back to the ensemble. Historical requests no longer call the live pipeline.

`sim.html` exposes `window.NUHI3D.applyAuthoritativeState(payload)` and
`selectCityByKey(cityKey)`. The HUD applies the API payload directly to the
3D dataset (no synthetic CSV `DataTransfer` injection), and HUD city
selection is synchronized into the 3D inspector. A browser test caught and
fixed a bridge scoping bug (`refreshPolicyBtns` is local to `wireControls`).

### 4. Full end-to-end browser and API validation — done

- **Tests:** full suite **34 passed** (incl. 7 new tests in
  `test_lstm_live_scaler_and_simulate.py` covering scaler schema/proof,
  sequence consecutiveness, a synthetic-weather live 50/50 prediction with
  plausible °C LSTM outputs, historical-mode distinctness/authoritativeness,
  and bridge wiring), plus the pre-existing JEV/PPO integrity tests.
- **API e2e (12/12 checks):** `/health/live`; `/sim` bridge present;
  `/api/simulate` ensemble/lightgbm/lstm historical replays (731 days each,
  allocations sum to budget, modes mutually distinct); live 50/50 tomorrow
  forecast (14 cities, JEV PASS); `POST /api/v1/pipeline/run-live` persisted
  to the real schema (`persistence_status: saved`) and retrievable via
  `/api/v1/pipeline/runs/{id}`; offline agent briefing succeeded on the live
  run. Run-live persistence now uses the actual `PipelineRun` /
  `CityForecast` / `AllocationDecision` / `CityAllocation` / `JevEvaluation`
  schema and degrades honestly (`persistence_status`, `pipeline_run_id: null`)
  if the database is unreachable instead of failing the forecast.
- **Browser e2e:** live mode syncs automatically on page load
  (`LIVE MODEL SYNCED`, Day 1/1, target 2026-12-12, no console errors) and
  historical replay syncs the timeline scene (Day 731/731, 2025-12-31) with
  matching HUD table, pillars, and provenance label.

## Follow-up feature round (same day)

- **Forecast verification loop**: new `forecast_verifications` table and
  endpoints (`POST/GET /api/v1/verification/{id}`,
  `GET /api/v1/verification/bias/summary`). Verification fetches ERA5
  archive actuals for a persisted run's target date, stores per-city
  ensemble + LightGBM/LSTM component errors (components are persisted in run
  metadata), and reports rolling bias/MAE. `run-live` accepts
  `apply_bias_correction=true` to subtract verified bias (≥2 samples/city).
  Proven end-to-end against real archive actuals (seeded +1/+2 °C offsets
  recovered exactly).
- **Calibration**: `reports/forecasting/calibration/conformal_calibration.json`
  (per-city 80/95% conformal intervals; Platt heatwave probability —
  temporal-split Brier 0.0454 vs 0.0466 legacy on 2023; disagreement
  threshold). Live/simulate cities carry intervals, calibrated
  probabilities, component breakdowns, and a disagreement flag; the HUD
  shows the interval range.
- **Fairness explanations & comparison**: every simulate city carries
  cumulative units before/after, floor target, JEV-moved units, and a
  deterministic explanation (shown in the HUD hero card). Optional
  `compare_policy` runs a second authoritative PPO rollout on identical
  forecasts. Stale-cache fallback with explicit labelling, scenario URL
  hashes, and JSON export were added to the HUD.
- **Multi-day forecasting**: direct LightGBM models for h=2–7 days trained
  and validated (`reports/forecasting/multiday/`; validation MAE h2
  0.645/1.096 °C → h7 0.763/1.206 °C mean/max, beating persistence at every
  horizon). Simulator `live_multiday` mode = h1 50/50 ensemble + h2–7 direct
  LightGBM rolled through the allocator (browser-verified Day 7/7). No
  multi-horizon LSTM checkpoint yet (documented in the summary artifact).
- **Historical dataset restored**: `scripts/build_era5_daily_from_archive.py`
  rebuilt `data/processed/era5_daily_2010_2025/era5_daily_2010_2025.csv`
  (81,816 rows). `/health/ready` now returns 200 and the historical
  forecast endpoint works end-to-end. The CSV is a generated local artifact
  (rebuildable; not suited to git).
- **Reports audit**: `REPORTS_AUDIT_2026-12-12.md` — all headline metrics
  recomputed exactly from raw CSVs; outer research package synced to the
  canonical inner copy (11/11 files identical); missing mean-persistence
  baseline row added.

Validation after this round: full test suite **39 passed**; API e2e
**19/19 checks** (including verification, bias correction, multiday,
historical endpoint); browser live + historical + multiday syncs verified
with no console errors.

## Honest remaining limitations

- **Live ≠ ground-truth sensors.** Live inputs are fresh Open-Meteo
  operational weather-model/analysis values at the city coordinates; the
  models were trained on ERA5 reanalysis. Inference is genuine, but there
  is a domain-shift caveat. Live reward metrics use predicted-as-actual
  temperatures (the future actual is unknowable), so they are planning
  diagnostics, not verified outcomes. (Bias correction mitigates measured
  drift only after verification data accumulates.)
- **Multi-day is LightGBM-direct only.** h=1 remains the 50/50 ensemble;
  h=2–7 have no LSTM counterpart yet, and conformal intervals are calibrated
  for h=1 only (HUD shows "n/a at this horizon" for multiday).
- `sim.html` still contains its labelled synthetic seasonal demo as the
  pre-sync fallback; once API state is applied the provenance label shows
  the authoritative source. Some secondary chart panels inside the original
  simulator remain client-side heuristics and are not API outputs.
- A throwaway SQLite database (`NUHI_DATABASE_URL`) was used for local e2e
  validation; production continues to use the `.env` PostgreSQL configuration.
- Open-Meteo rate limits (hourly quota) can delay archive rebuilds and
  verification fetches; both paths retry with capped backoff and honest
  error reporting.
