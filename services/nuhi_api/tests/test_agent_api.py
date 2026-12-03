from fastapi.testclient import TestClient

import services.nuhi_api.app.main as main_module
from services.nuhi_api.tests.test_agent_service import _sample_run

client = TestClient(main_module.app)


def test_agent_briefing_endpoint_verified(monkeypatch):
    saved = []
    monkeypatch.setattr(
        main_module.agent_service, "run_loader", lambda run_id: _sample_run("ok")
    )
    monkeypatch.setattr(
        main_module,
        "save_agent_run",
        lambda *, pipeline_run_id, result, scenario=None: saved.append(result) or 101,
    )

    resp = client.post(
        "/api/v1/agent/briefing",
        json={"pipeline_run_id": 7, "llm_mode": "offline"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["jev_verified"] is True
    assert body["grounding_pass"] is True
    assert body["agent_run_id"] == 101
    assert len(saved) == 1


def test_agent_briefing_endpoint_blocks_failed_jev(monkeypatch):
    monkeypatch.setattr(
        main_module.agent_service, "run_loader", lambda run_id: _sample_run("failed")
    )
    monkeypatch.setattr(
        main_module,
        "save_agent_run",
        lambda *, pipeline_run_id, result, scenario=None: 102,
    )

    resp = client.post(
        "/api/v1/agent/briefing",
        json={"pipeline_run_id": 7, "llm_mode": "offline"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "blocked"
    assert body["jev_verified"] is False


def test_agent_what_if_endpoint_deterministic_reallocation(monkeypatch):
    monkeypatch.setattr(
        main_module.agent_service, "run_loader", lambda run_id: _sample_run("ok")
    )
    monkeypatch.setattr(
        main_module,
        "save_agent_run",
        lambda *, pipeline_run_id, result, scenario=None: 103,
    )

    resp = client.post(
        "/api/v1/agent/what-if",
        json={
            "pipeline_run_id": 7,
            "total_units": 3,
            "city_temp_deltas": {"kano": 2.0},
            "llm_mode": "offline",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["what_if_result"]["total_units"] == 3
    kano = [c for c in body["what_if_result"]["city_deltas"] if c["city_key"] == "kano"][0]
    assert kano["scenario_predicted_max"] == 43.5


def test_agent_runs_history_endpoint(monkeypatch):
    monkeypatch.setattr(
        main_module,
        "list_agent_runs",
        lambda *, pipeline_run_id, limit=20: [
            {"id": 101, "pipeline_run_id": pipeline_run_id, "status": "completed"}
        ],
    )

    resp = client.get("/api/v1/agent/runs/7")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert body["runs"][0]["id"] == 101
