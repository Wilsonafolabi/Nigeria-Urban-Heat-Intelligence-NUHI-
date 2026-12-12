# NUHI Repair Final Report

## Corrections completed

- Restored valid Python syntax in `services/nuhi_api/app/live_forecast.py` and compiled all repaired core modules successfully.
- Removed the live 50/50 ensemble fallback that silently substituted LightGBM predictions.
- Replaced silent PPO fallback with explicit unknown-policy HTTP errors.
- Added one-day Gymnasium live-state support in `scripts/heat_monitoring_env.py`; no duplicate artificial forecast date is required.
- Added deterministic JEV projection and raw/corrected/final allocation fields in `services/nuhi_api/app/allocation_service.py`.
- Added 3D/API state fields for raw PPO, JEV-corrected, final-verified, cumulative allocations and JEV audit status.
- Added tests covering JEV budget conservation, city caps, non-negativity, invalid intervention, actual PPO loading, Hamilton apportionment, research CSV existence, and 70-D live observations.

## Test result

Targeted validation: **18 passed, 4 subtests passed**.

Existing JEV tests remain passing: 12 passed, 4 subtests passed.

## Working components

- Genuine LightGBM artifacts.
- Genuine PyTorch LSTM checkpoint.
- Genuine PPO and fairness-aware PPO checkpoints.
- Historical forecast CSV artifacts.
- Deterministic Hamilton apportionment.
- Deterministic JEV projection.
- 14-city Gymnasium environment.
- WebGL `sim.html` renderer preserved.

## Honest unresolved limitations

- Live 50/50 inference is unavailable until `lstm_live_scaler.json` and valid 30-day live feature sequences are available.
- The historical API feature dataset `data/processed/era5_daily_2010_2025/era5_daily_2010_2025.csv` is absent, so genuine historical API replay cannot run until it is present.
- `sim.html` still contains an intentionally labelled synthetic 2024 generator and must remain clearly separated from live/model output.
- Live deployment is not claimed while only Open-Meteo observations or the partial LightGBM prerequisites are available.
