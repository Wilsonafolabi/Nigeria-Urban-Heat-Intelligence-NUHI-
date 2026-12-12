# Nigeria Urban Heat Intelligence (NUHI)

**Reinforcement Learning for Adaptive Urban Heat Monitoring: Integrating Spatial-Temporal Temperature Forecasting and Resource Allocation Across Nigerian Cities**

## Overview
NUHI is a reproducible climate-AI and safe reinforcement learning benchmark spanning **14 Nigerian cities** across all six geopolitical zones from **2010 to 2025** (1,963,584 hourly ECMWF ERA5 records aggregated into 81,816 city-days):

1. **Leakage-Free Spatio-Temporal Forecasting** (`scripts/`, `notebook/00`-`09`, `NUHI_LSTM_Benchmark.ipynb`):
   - Strict chronological splits: Train (2010-2021), Validation (2022-2023), and Held-Out Test (2024-2025).
   - Equal-weight **50/50 LightGBM (No-ONI) + Two-Layer PyTorch LSTM** ensemble achieving `0.5542 C` MAE (next-day mean temp) and `0.9494 C` MAE (next-day max temp) on 2024-2025 held-out observations.
2. **Fairness-Aware Reinforcement Learning & Closed-Loop JEV Verification** (`scripts/heat_monitoring_env.py`, `notebook/10`-`17`):
   - Standalone Gymnasium MDP (`HeatMonitoringEnv`) allocating B = 7 integer monitoring units/day via deterministic largest-remainder (Hamilton) apportionment.
   - **Fairness-Aware PPO** (lambda_fair = 0.10) paired with a 4-stage causal **Justification-Evidence-Verdict (JEV)** safety shield enforcing daily budget conservation, per-city daily caps (C_max = 2), and rolling cumulative fairness floors (F(731) = 182 units/city).
3. **3D Spatio-Temporal Diagnostics** (`notebook/18`-`19`, `sim.html`):
   - Static 3D temperature and allocation surfaces (Figures 18A-18E) and an interactive WebGL replay viewer (`sim.html`).

## Quickstart: Verify the Gymnasium Environment & JEV Shield
    pip install gymnasium stable-baselines3 torch lightgbm pandas numpy scipy matplotlib
    python scripts/heat_monitoring_env.py
    python scripts/evaluate_closed_loop_jev.py

## Operational Modes

- **Historical Research Replay**: use existing 2015–2021, 2022–2023, or 2024–2025 forecast CSV artifacts. These are genuine research outputs, not live observations.
- **Model Forecast Demonstration**: replay existing LightGBM, LSTM, or 50/50 ensemble historical predictions.
- **SYNTHETIC DEMO**: deterministic seasonal 2024 climate dynamics in `sim.html`. It is clearly not observed ERA5 or live weather data.
- **LIVE FORECAST**: requires fresh Open-Meteo observations plus the complete 50/50 ensemble prerequisites. The live route reports missing dependencies instead of substituting models or values.

## Running the 3D Interface

From the `nuhi` directory:

```powershell
uvicorn services.nuhi_api.app.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/sim`.

## Tests

```powershell
python -m pytest services/nuhi_api/tests/test_nuhi_integrity.py services/nuhi_api/tests/test_jev_service.py -q
```

## Live 50/50 Ensemble Dependencies

A genuine live ensemble requires:

- `reports/forecasting/lstm_benchmark/models/lstm_refit_2010_2021.pt`
- `reports/forecasting/lstm_benchmark/lstm_live_scaler.json`
- Complete 30-day per-city feature sequences from fresh hourly observations

The historical processed ERA5 CSV is needed for the historical API feature endpoint, but it is not a substitute for fresh live observations.

## Repository Structure
- `data/metadata/` - ERA5 grid coordinates, city metadata, and ingestion manifests (2010-2025).
- `scripts/` - Leakage-free forecasting pipelines (`train_lightgbm_corrected.py`, `run_oni_ablation_corrected.py`), standalone Gymnasium MDP (`heat_monitoring_env.py`), and closed-loop JEV evaluation (`evaluate_closed_loop_jev.py`).
- `notebook/` - End-to-end chronological experiments (`00` through `19` and `NUHI_LSTM_Benchmark.ipynb`).
- `reports/` - Consolidated metrics, trained models, moving-block bootstrap tables, and JEV verification logs.
- `services/nuhi_api/` - FastAPI + PostgreSQL inference service scaffold (companion systems-deployment work).

