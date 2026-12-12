"""Live 50/50 scaler, 30-day sequence, and /api/simulate synchronization tests.

These guard the previously outstanding items:
  * lstm_live_scaler.json exists with the exact training protocol schema
    (86 scaled inputs incl. standardized city dummies, Y inverse stats),
    and reproduces the stored LSTM validation predictions.
  * Live feature engineering rejects non-consecutive trailing windows.
  * /api/simulate returns one authoritative state (metrics + days + cities
    + csv) and historical modes select their own model columns instead of
    silently falling back to the ensemble.
  * The /sim HUD consumes that state and sim.html exposes the NUHI3D bridge.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SCALER_PATH = ROOT / "reports/forecasting/lstm_benchmark/lstm_live_scaler.json"
CONFIG_PATH = ROOT / "reports/forecasting/lstm_benchmark/lstm_experiment_config.json"


def test_lstm_live_scaler_schema_and_provenance():
    assert SCALER_PATH.exists(), "lstm_live_scaler.json must be restored (scripts/reconstruct_lstm_live_scaler.py)"
    scaler = json.loads(SCALER_PATH.read_text(encoding="utf-8"))
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    assert scaler["feature_columns"] == config["feature_columns"]
    assert len(scaler["feature_columns"]) == 72
    assert scaler["city_order"] == [
        "abeokuta", "abuja", "benin_city", "enugu", "ibadan", "ile_ife", "jos",
        "kaduna", "kano", "lagos", "maiduguri", "onitsha", "osogbo", "port_harcourt",
    ]
    assert len(scaler["x_mean"]) == len(scaler["x_scale"]) == 86
    assert len(scaler["y_mean"]) == len(scaler["y_scale"]) == 2
    assert all(np.isfinite(scaler["x_mean"] + scaler["x_scale"] + scaler["y_mean"] + scaler["y_scale"]))
    assert all(float(s) > 0 for s in scaler["x_scale"] + scaler["y_scale"])
    assert set(scaler["imputer_median"]) == set(scaler["feature_columns"])

    proof = scaler["provenance"]["validation_reproduction"]
    assert proof["matched_rows"] == 10220
    assert proof["mae_vs_stored_mean_c"] <= 0.10
    assert proof["mae_vs_stored_max_c"] <= 0.10


def _synthetic_hourly_block(days: int = 80, skip_day_offset: int | None = None) -> dict:
    times = pd.date_range("2026-09-01", periods=days * 24, freq="h")
    if skip_day_offset is not None:
        keep = ~times.floor("D").isin([times[0].floor("D") + pd.Timedelta(days=skip_day_offset)])
        times = times[keep]
    n = len(times)
    hour = times.hour.to_numpy(dtype=float)
    day_index = (times.normalize() - times.normalize()[0]).days.to_numpy(dtype=float)
    diurnal = np.sin(2 * np.pi * (hour - 9) / 24.0)
    temperature = 28.0 + 4.0 * diurnal + 0.02 * day_index
    return {
        "hourly": {
            "time": [str(t) for t in times],
            "temperature_2m": temperature.tolist(),
            "relative_humidity_2m": (70.0 - 15.0 * diurnal).tolist(),
            "dew_point_2m": (temperature - 6.0).tolist(),
            "precipitation": np.zeros(n).tolist(),
            "pressure_msl": np.full(n, 1013.0).tolist(),
            "cloud_cover": np.full(n, 20.0).tolist(),
            "wind_speed_10m": np.full(n, 3.0).tolist(),
            "wind_direction_10m": np.full(n, 180.0).tolist(),
            "shortwave_radiation": np.maximum(0.0, 600.0 * np.sin(np.pi * np.clip((hour - 6) / 12.0, 0, 1))).tolist(),
        }
    }


def test_engineer_city_daily_rejects_non_consecutive_tail():
    from services.nuhi_api.app.live_forecast import _engineer_city_daily

    # Drop one complete day inside the trailing 62-day window: lag/rolling
    # row shifts would otherwise silently cross the gap.
    block = _synthetic_hourly_block(days=80, skip_day_offset=40)
    with pytest.raises(ValueError, match="non-consecutive"):
        _engineer_city_daily("lagos", block)


def test_engineer_city_daily_complete_tail_has_no_nan_lstm_features():
    from services.nuhi_api.app.live_forecast import _engineer_city_daily

    scaler = json.loads(SCALER_PATH.read_text(encoding="utf-8"))
    daily = _engineer_city_daily("lagos", _synthetic_hourly_block(days=80))
    tail = daily.iloc[-30:]
    assert len(tail) == 30
    assert np.isfinite(tail[scaler["feature_columns"]].to_numpy(dtype=float)).all()


@pytest.fixture(scope="module")
def live_bundle():
    from services.nuhi_api.app.live_forecast import _engineer_city_daily, _predict_ensemble_all_cities, get_bundle
    from heat_monitoring_env import NUHI_CITIES

    bundle = get_bundle()
    frames = {c: _engineer_city_daily(c, _synthetic_hourly_block(days=80)) for c in NUHI_CITIES}
    forecasts = _predict_ensemble_all_cities(bundle, frames)
    return bundle, forecasts


def test_live_bundle_loads_lstm_with_restored_scaler(live_bundle):
    bundle, forecasts = live_bundle
    assert bundle.lstm_load_error is None
    assert bundle.lstm_model is not None
    assert bundle.lstm_scaler is not None
    assert len(forecasts) == 14
    # LSTM outputs are inverse-transformed to degC: values near 0 would
    # prove the standardized targets were used raw.
    assert forecasts["lstm_mean"].between(5, 50).all()
    assert forecasts["lstm_max"].between(5, 55).all()
    assert forecasts["predicted_temperature_2m_mean_next_day"].between(5, 50).all()
    assert (forecasts["predicted_temperature_2m_max_next_day"] >= forecasts["predicted_temperature_2m_mean_next_day"]).all()


def test_sim_html_bridge_and_hud_consumption_wiring():
    sim_html = (ROOT / "sim.html").read_text(encoding="utf-8")
    live_py = (ROOT / "services/nuhi_api/app/live_forecast.py").read_text(encoding="utf-8")
    assert "window.NUHI3D" in sim_html
    assert "applyAuthoritativeState" in sim_html
    assert "applyAuthoritativeState" in live_py
    # The old synthetic-CSV DataTransfer injection must be gone.
    assert "DataTransfer" not in live_py


def test_simulate_historical_modes_are_distinct_and_authoritative():
    from fastapi.testclient import TestClient

    from services.nuhi_api.app.main import app

    client = TestClient(app, raise_server_exceptions=False)
    responses = {}
    for source in ("ensemble", "lightgbm"):
        res = client.post(
            "/api/simulate",
            json={
                "policy": "ppo_heat_monitoring_fairness_aware",
                "forecast_source": source,
                "budget": 7,
                "heat_shock_c": 0.0,
                "jev_shield": True,
                "force_refresh": False,
            },
        )
        assert res.status_code == 200, res.text[:500]
        payload = res.json()
        responses[source] = payload
        assert payload["mode"] == "HISTORICAL RESEARCH REPLAY"
        assert len(payload["cities"]) == 14
        assert payload["metrics"]["days"] == 731
        assert len(payload["days"]) == 731
        assert sum(payload["final_verified_allocated_units"]) == 7
        assert payload["csv"].startswith("date,city,pred_tmax,allocated_units")
        # cities / days / csv describe the same final day.
        last_day = payload["days"][-1]
        assert last_day["date"] == payload["target_date"]
        for city in payload["cities"]:
            assert abs(city["predicted_max"] - last_day["predicted_max_by_city"][city["city_key"]]) < 1e-9
            assert city["allocated_units"] == last_day["allocated_units_by_city"][city["city_key"]]

    ens = {c["city_key"]: c["predicted_max"] for c in responses["ensemble"]["cities"]}
    lgb = {c["city_key"]: c["predicted_max"] for c in responses["lightgbm"]["cities"]}
    assert any(abs(ens[k] - lgb[k]) > 0.01 for k in ens), "lightgbm mode fell back to ensemble predictions"


def test_simulate_unknown_forecast_source_is_422():
    from fastapi.testclient import TestClient

    from services.nuhi_api.app.main import app

    client = TestClient(app, raise_server_exceptions=False)
    res = client.post("/api/simulate", json={"forecast_source": "bogus"})
    assert res.status_code == 422
