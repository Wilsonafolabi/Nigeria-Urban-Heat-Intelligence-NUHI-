"""Verification loop, calibration artifact, bias correction, and multiday tests."""
from datetime import date
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def test_calibration_artifact_intervals_and_platt():
    path = ROOT / "reports/forecasting/calibration/conformal_calibration.json"
    assert path.exists()
    cal = json.loads(path.read_text(encoding="utf-8"))
    assert cal["n_validation_rows"] == 10220
    for city, vals in cal["conformal"]["per_city"].items():
        assert vals["n"] == 730
        assert 0 < vals["q80_max"] < vals["q95_max"]
        assert 0 < vals["q80_mean"] < vals["q95_mean"]
    split = cal["heatwave_probability"]["temporal_split_evaluation"]
    assert split["brier_platt"] < split["brier_legacy_heuristic"]
    assert cal["ensemble_disagreement"]["high_disagreement_threshold_c"] > 0


def test_calibrated_probability_and_bias_correction_helpers():
    from services.nuhi_api.app.live_forecast import (
        _apply_bias_correction,
        _calibrated_heatwave_prob,
        _conformal_halfwidth,
    )

    cal = json.loads((ROOT / "reports/forecasting/calibration/conformal_calibration.json").read_text(encoding="utf-8"))
    assert _calibrated_heatwave_prob(40.0, 35.0, cal) > _calibrated_heatwave_prob(30.0, 35.0, cal)
    hw = _conformal_halfwidth("lagos", "max", 80, cal)
    assert hw is not None and hw > 0

    fc = pd.DataFrame(
        [
            {
                "city_key": "lagos",
                "predicted_temperature_2m_mean_next_day": 28.0,
                "predicted_temperature_2m_max_next_day": 33.0,
                "actual_temperature_2m_max_next_day": 33.0,
                "threshold_p90_c": 34.0,
                "heatwave_prob": 0.5,
            },
            {
                "city_key": "kano",
                "predicted_temperature_2m_mean_next_day": 30.0,
                "predicted_temperature_2m_max_next_day": 38.0,
                "actual_temperature_2m_max_next_day": 38.0,
                "threshold_p90_c": 39.0,
                "heatwave_prob": 0.5,
            },
        ]
    )
    adjusted, applied = _apply_bias_correction(
        fc, {"lagos": (1.0, 2.0)}, {"lagos": 34.0, "kano": 39.0}, cal
    )
    assert adjusted.loc[0, "predicted_temperature_2m_mean_next_day"] == 27.0
    assert adjusted.loc[0, "predicted_temperature_2m_max_next_day"] == 31.0
    assert adjusted.loc[1, "predicted_temperature_2m_max_next_day"] == 38.0  # untouched city
    assert applied["lagos"]["correction_max_c"] == -2.0


def test_verification_service_with_fake_actuals():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from services.nuhi_api.app.database import Base, CityForecast, PipelineRun
    from services.nuhi_api.app.verification_service import (
        bias_correction_map,
        bias_summary,
        verify_pipeline_run,
    )

    engine = create_engine("sqlite://")
    Base.metadata.create_all(
        bind=engine,
        tables=[Base.metadata.tables["pipeline_runs"], Base.metadata.tables["city_forecasts"], Base.metadata.tables["forecast_verifications"]],
    )
    Session = sessionmaker(bind=engine)
    with Session() as db:
        run = PipelineRun(
            pipeline_name="live_operational_forecast",
            origin_date=date(2026, 12, 11),
            forecast_date=date(2026, 12, 12),
            status="success",
            city_count=2,
            total_units=7,
            model_metadata={
                "component_predictions": {
                    "lagos": {"lgb_mean": 28.5, "lgb_max": 32.5, "lstm_mean": 27.5, "lstm_max": 31.5},
                    "kano": {"lgb_mean": 30.5, "lgb_max": 38.5, "lstm_mean": 29.5, "lstm_max": 37.5},
                }
            },
        )
        db.add(run)
        db.flush()
        db.add_all([
            CityForecast(pipeline_run_id=run.id, city_key="lagos", predicted_mean=28.0, predicted_max=32.0, forecast_risk=0.4, risk_threshold=34.0),
            CityForecast(pipeline_run_id=run.id, city_key="kano", predicted_mean=30.0, predicted_max=38.0, forecast_risk=0.6, risk_threshold=39.0),
        ])
        db.commit()
        run_id = run.id

        def fake_actuals(_target):
            return {"lagos": (27.0, 30.0), "kano": (29.0, 37.0)}

        result = verify_pipeline_run(db, run_id, actuals_fetcher=fake_actuals)
        assert result["n_cities_verified"] == 2
        assert result["mae_max_c"] == pytest.approx(1.5)
        assert result["bias_max_c"] == pytest.approx(1.5)
        lagos_row = next(c for c in result["cities"] if c["city_key"] == "lagos")
        assert lagos_row["lgb_max"] == 32.5 and lagos_row["lstm_max"] == 31.5

        summary = bias_summary(db)
        assert summary["cities"]["lagos"]["bias_max_c"] == pytest.approx(2.0)
        # Only one verified sample per city -> below min_samples=2 threshold.
        assert bias_correction_map(db, min_samples=2) == {}
        assert set(bias_correction_map(db, min_samples=1)) == {"lagos", "kano"}


def test_multiday_models_exist_and_summary_beats_persistence_somewhere():
    summary_path = ROOT / "reports/forecasting/multiday/multiday_lightgbm_summary.json"
    if not summary_path.exists():
        pytest.skip("multi-day LightGBM artifact not built in this environment")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert set(summary["horizons"]) == {"2", "3", "4", "5", "6", "7"}
    for horizon, targets in summary["horizons"].items():
        for target in ("mean", "max"):
            assert (ROOT / targets[target]["model_file"]).exists()
    assert any(
        summary["horizons"][h][t]["val_mae_c"] < summary["horizons"][h][t]["persistence_val_mae_c"]
        for h in summary["horizons"]
        for t in ("mean", "max")
    )


def test_simulate_budget14_runs_with_sensitivity_warning():
    from fastapi.testclient import TestClient

    from services.nuhi_api.app.main import app

    client = TestClient(app, raise_server_exceptions=False)
    res = client.post(
        "/api/simulate",
        json={
            "policy": "ppo_heat_monitoring_fairness_aware",
            "forecast_source": "ensemble",
            "budget": 14,
            "heat_shock_c": 0.0,
            "jev_shield": True,
        },
    )
    assert res.status_code == 200, res.text[:500]
    payload = res.json()
    assert sum(payload["final_verified_allocated_units"]) == 14
    assert payload["budget"] == 14
    assert payload["budget_warning"] and "B=7" in payload["budget_warning"]
    assert payload["jev_verdict"] == "PASS"


def test_fetch_causal_retries_on_429_then_succeeds(monkeypatch):
    import io as _io
    import json as _json
    import urllib.error
    import urllib.request
    from email.message import Message

    import services.nuhi_api.app.live_forecast as lf

    sleeps: list[float] = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return _json.dumps({"hourly": {"time": []}}).encode()

    hdr = Message()
    hdr["Retry-After"] = "1"
    calls = {"n": 0}

    def fake_urlopen(req, timeout=None):
        calls["n"] += 1
        if calls["n"] < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", hdr, _io.BytesIO(b"{}"))
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = lf._fetch_causal_hourly_open_meteo()
    assert calls["n"] == 3
    assert sleeps == [1, 1]
    assert out == [{"hourly": {"time": []}}]


def test_live_cache_fresh_helper():
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    import pandas as pd

    from services.nuhi_api.app.live_forecast import _live_cache_fresh

    now = datetime.now(timezone.utc)
    fresh = SimpleNamespace(latest_live_fc_df=pd.DataFrame({"a": [1]}), latest_live_at=now - timedelta(minutes=5))
    old = SimpleNamespace(latest_live_fc_df=pd.DataFrame({"a": [1]}), latest_live_at=now - timedelta(hours=2))
    empty = SimpleNamespace(latest_live_fc_df=None, latest_live_at=None)
    assert _live_cache_fresh(fresh) is True
    assert _live_cache_fresh(old) is False
    assert _live_cache_fresh(empty) is False


def test_hud_new_feature_wiring():
    live_py = (ROOT / "services/nuhi_api/app/live_forecast.py").read_text(encoding="utf-8")
    for needle in ("hero-why", "hero-range", "gym-compare", "fc-export-btn", "live_multiday", "STALE CACHE", "applyHashScenario"):
        assert needle in live_py, needle
