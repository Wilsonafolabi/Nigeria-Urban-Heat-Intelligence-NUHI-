from services.nuhi_api.app.agent_service import (
    AgentRunRequest,
    AgentService,
    WhatIfScenario,
)


def _sample_run(jev_status: str = "ok") -> dict:
    return {
        "pipeline_run_id": 7,
        "origin_date": "2025-03-14",
        "forecast_date": "2025-03-15",
        "city_count": 2,
        "total_units": 5,
        "forecasts": [
            {
                "city_key": "kano",
                "predicted_mean": 34.2,
                "predicted_max": 41.5,
                "forecast_risk": 0.92,
                "risk_threshold": 39.0,
            },
            {
                "city_key": "lagos",
                "predicted_mean": 29.8,
                "predicted_max": 33.4,
                "forecast_risk": 0.35,
                "risk_threshold": 34.0,
            },
        ],
        "allocation": {
            "total_units": 5,
            "high_risk_city_count": 1,
            "unserved_high_risk_count": 0,
            "fairness_penalty": 0.0,
            "city_allocations": [
                {"city_key": "kano", "allocated_units": 4, "forecast_risk": 0.92},
                {"city_key": "lagos", "allocated_units": 1, "forecast_risk": 0.35},
            ],
        },
        "jev_evaluation": {
            "api_status": jev_status,
            "verification_summary": {"passed": jev_status == "ok"},
        },
    }


def test_blocks_unverified_jev_run():
    service = AgentService(run_loader=lambda run_id: _sample_run(jev_status="failed"))
    res = service.run(AgentRunRequest(pipeline_run_id=7, llm_mode="offline"))
    assert res["status"] == "blocked"
    assert res["jev_verified"] is False
    assert "JEV verification gate" in res["gate_error"]


def test_offline_verified_briefing_passes_grounding():
    service = AgentService(run_loader=lambda run_id: _sample_run("ok"))
    res = service.run(AgentRunRequest(pipeline_run_id=7, llm_mode="offline"))
    assert res["status"] == "completed"
    assert res["jev_verified"] is True
    assert res["grounding_pass"] is True
    assert res["numeric_faithfulness_score"] == 1.0
    assert "kano" in res["narrative"]


def test_numeric_grounding_catches_hallucination_and_self_corrects():
    calls = {"count": 0}

    def flaky_llm(system_prompt: str, user_prompt: str) -> tuple[str, str]:
        calls["count"] += 1
        if calls["count"] == 1:
            return "Kano hits 49.9C and receives 12 units.", "mock-groq"
        return "Kano hits 41.5C (threshold 39.0C) and receives 4 units.", "mock-groq"

    service = AgentService(
        run_loader=lambda run_id: _sample_run("ok"),
        llm_callable=flaky_llm,
    )
    res = service.run(AgentRunRequest(pipeline_run_id=7, llm_mode="groq", max_retries=2))
    assert calls["count"] == 2
    assert res["status"] == "completed"
    assert res["retry_count"] == 1
    assert res["grounding_pass"] is True
    assert res["fallback_triggered"] is False
    assert "41.5C" in res["narrative"]


def test_persistent_hallucination_falls_back_to_deterministic_template():
    def always_bad_llm(system_prompt: str, user_prompt: str) -> tuple[str, str]:
        return "Invented alert: 99.9C with 88 units.", "mock-groq"

    service = AgentService(
        run_loader=lambda run_id: _sample_run("ok"),
        llm_callable=always_bad_llm,
    )
    res = service.run(AgentRunRequest(pipeline_run_id=7, llm_mode="groq", max_retries=1))
    assert res["status"] == "completed"
    assert res["fallback_triggered"] is True
    assert res["grounding_pass"] is True
    assert "99.9" not in res["narrative"]


def test_what_if_delegates_to_deterministic_optimizer():
    def fake_optimizer(forecasts: list[dict], total_units: int | None) -> dict:
        units = total_units if total_units is not None else 5
        return {
            "total_units": units,
            "high_risk_city_count": 1,
            "unserved_high_risk_count": 0,
            "fairness_penalty": 0.0,
            "city_allocations": [
                {"city_key": "kano", "allocated_units": units, "forecast_risk": 0.92},
                {"city_key": "lagos", "allocated_units": 0, "forecast_risk": 0.35},
            ],
        }

    service = AgentService(
        run_loader=lambda run_id: _sample_run("ok"),
        what_if_optimizer=fake_optimizer,
    )
    res = service.run(
        AgentRunRequest(
            pipeline_run_id=7,
            mode="what_if",
            scenario=WhatIfScenario(total_units=3, city_temp_deltas={"kano": 2.0}),
            llm_mode="offline",
        )
    )
    assert res["status"] == "completed"
    assert res["what_if_result"]["total_units"] == 3
    kano_delta = [c for c in res["what_if_result"]["city_deltas"] if c["city_key"] == "kano"][0]
    assert kano_delta["delta_units"] == -1
    assert kano_delta["scenario_predicted_max"] == 43.5
