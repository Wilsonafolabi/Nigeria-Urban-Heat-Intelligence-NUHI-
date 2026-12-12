# NUHI Technical Audit — 2026-12-12

> **SUPERSEDED (same day):** this snapshot describes the pre-repair state.
> The scaler absence, dataset absence, silent fallbacks, and simulator
> mixing bugs listed below have been fixed and verified — see
> `NUHI_REPAIR_FINAL_REPORT.md` (current status) and
> `REPORTS_AUDIT_2026-12-12.md` (artifact-by-artifact audit).

## Scope and verdict

The repository contains substantial implementation and genuine research artifacts, but the operational pipeline had confirmed integration defects:

- The `3D` simulator is WebGL/Three.js and is preserved.
- Genuine LightGBM and PyTorch LSTM artifacts and PPO checkpoints exist.
- The historical test and forecast CSV files are legitimate research outputs.
- The synthetic 2024 climate generator is intentionally an interactive demonstration, clearly labelled in the UI.
- The live pipeline can genuinely fetch Open-Meteo observations, but the ensemble currently falls back to LightGBM alone when the LSTM live scaler or sequence data is unavailable.
- Historical API forecasting is blocked because `data/processed/era5_daily_2010_2025/era5_daily_2010_2025.csv` is absent.
- The LSTM live scaler `reports/forecasting/lstm_benchmark/lstm_live_scaler.json` is absent; therefore a 50/50 live ensemble cannot be claimed without it.

## Confirmed working components

1. `services/nuhi_api/app/live_forecast.py` serves the existing `sim.html` WebGL interface and fetches 70-day causal Open-Meteo data.
2. LightGBM correct models, LSTM weights, P90 thresholds, forecast CSVs and PPO checkpoints are present.
3. `scripts/heat_monitoring_env.py` contains the 14-city Gymnasium observation protocol, Hamilton apportionment and deterministic JEV projection.
4. The environment includes the fairness penalty in the reward when enabled.
5. Existing JEV service tests pass.

## Confirmed bugs and unsafe fallbacks

1. `/api/simulate` mixed live and historical states: it always returned live city cards and `target_date` even in historical or individual-model modes.
2. `/api/simulate` silently ran the live allocation again and used it for the left panel instead of the allocation from the selected authoritative historical state.
3. `_predict_ensemble_all_cities` silently changed the live model to LightGBM-only when LSTM inference prerequisites were missing.
4. The live pipeline duplicated a single live row into two env rows as a workaround for an environment that required at least two days. It mixed two dates and was not a valid live-state representation.
5. Historical `allocation_service.optimize()` returned the PPO result directly and did not apply the repository's deterministic JEV projection.
6. The historical API response omitted raw PPO proposal, JEV correction and final verification details.
7. Simulated 2024 UI values are separate client-side heuristics; they are valid only as labelled `SYNTHETIC DEMO`, not as model output.
8. Historical CSV upload is user-initiated verified replay, not live climate observation.

## Missing dependencies identified precisely

- `lstm_live_scaler.json` — required to scale live LSTM sequence features in the 50/50 ensemble.
- `data/processed/era5_daily_2010_2025/era5_daily_2010_2025.csv` — required for historical API feature construction.
- A production live ERA5/LSTM preprocessing pipeline — Open-Meteo can supply the input weather observations, but the missing live StandardScaler and no stored 30-day city sequence manifest prevent an honest reconstructed ensemble until supplied.

## Integrity classification

- **Historical research replay:** 2015–2021, 2022–2023 and 2024–2025 forecast CSV outputs and trained research models.
- **Model forecast demonstration:** model-specific historical forecast CSV replay (LightGBM, LSTM or 50/50 ensemble), clearly labelled and never described as live.
- **SYNTHETIC DEMO:** deterministic 2024 seasonal generator in `sim.html`; persistent UI labelling required.
- **Live Forecast:** only enabled after genuine fresh observations and complete model prerequisites are available.

## Baseline tests

Existing JEV service tests: 12 passed, 4 subtests passed. The full API suite showed an environment/test-runner interruption before this audit; targeted repairs and new focused tests follow.
