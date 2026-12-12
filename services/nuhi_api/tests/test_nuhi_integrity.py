from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from heat_monitoring_env import HeatMonitoringEnv, NUHI_CITIES, apply_jev_projection
from services.nuhi_api.app.allocation_service import AllocationService


def test_jev_budget_cap_and_non_negativity():
    proposed = np.array([6, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    corrected, audit = apply_jev_projection(proposed, np.zeros(14, dtype=np.int64), 1, 7, city_cap=2)
    assert int(corrected.sum()) == 7
    assert np.all(corrected >= 0)
    assert np.all(corrected <= 2)
    assert audit["post_budget_violation"] == 0
    assert audit["post_city_cap_violation"] == 0


def test_jev_invalid_negative_allocation_is_intervened():
    proposed = np.array([-1, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    corrected, audit = apply_jev_projection(proposed, np.zeros(14, dtype=np.int64), 1, 7, city_cap=2)
    assert np.all(corrected >= 0)
    assert np.all(corrected <= 2)
    assert corrected.sum() == 7
    assert audit["intervention"] == 1


def test_allocation_service_loads_actual_checkpoint():
    service = AllocationService()
    status = service.load()
    assert status["model"] == "ppo_heat_monitoring_fairness_aware.zip"
    assert status["observation_size"] == 70


def test_hamilton_allocation_is_integer_and_budget_conserving():
    priorities = np.linspace(0.1, 1.0, 14)
    allocation = AllocationService.allocate(priorities)
    assert allocation.dtype.kind in "iu"
    assert allocation.sum() == 7
    assert np.all(allocation >= 0)
    assert np.all(allocation <= 2)


def test_historical_csv_forecasts_are_real_research_artifacts():
    root = ROOT
    path = root / "reports" / "forecasting" / "rl_forecasts" / "test_forecasts_2024_2025.csv"
    assert path.exists()
    frame = pd.read_csv(path)
    assert len(frame) > 0
    assert {"city_key", "forecast_date", "predicted_temperature_2m_mean_next_day"}.issubset(frame.columns)


def test_environment_one_day_live_state_shape():
    thresholds = pd.read_csv(ROOT / "reports" / "rl" / "city_heat_thresholds_train_p90.csv")
    dates = ["2026-12-13"]
    rows = []
    for date in dates:
        for i, city in enumerate(NUHI_CITIES):
            rows.append({
                "forecast_date": date,
                "city_key": city,
                "predicted_temperature_2m_mean_next_day": 27.0 + i * 0.1,
                "predicted_temperature_2m_max_next_day": 34.0 + i * 0.1,
                "actual_temperature_2m_max_next_day": 34.0 + i * 0.1,
            })
    env = HeatMonitoringEnv(
        pd.DataFrame(rows), thresholds, cities=NUHI_CITIES,
        random_start=False, jev_shield=True,
    )
    obs, info = env.reset(seed=42)
    assert obs.shape == (70,)
    assert info["date"] == "2026-12-13"
