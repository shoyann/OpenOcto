from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from openocto.ui.app import AssistantAction, DashboardService, StartRequest, create_app


class FakeService:
    def __init__(self, root: Path):
        self.output_dir = root
        self.settings = SimpleNamespace(model_dump=lambda **kwargs: {"model": "test", "api_key": "secret"})
        self._control = None
        self.started = None

    def _active(self):
        return False

    def status(self):
        return {"state": "idle", "active": False, "notes": []}

    def frame_png(self):
        return None

    def start(self, payload):
        self.started = payload
        return {"state": "starting"}

    def reset(self):
        return {"state": "idle"}

    def pause(self):
        raise ValueError("No running experiment to pause")

    def artifacts(self):
        return []


def test_local_dashboard_and_control_contract(tmp_path):
    service = FakeService(tmp_path)
    with TestClient(create_app(service)) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "No simulator frame recorded yet" in page.text
        assert client.get("/api/frame.png").status_code == 204
        assert client.get("/api/status").json()["state"] == "idle"
        assert "api_key" not in client.get("/api/config").json()
        assert client.post("/api/start", json={"mode": "engineering", "seed": 1000}).status_code == 200
        assert service.started.mode == "engineering"
        assert client.post("/api/pause").status_code == 409
        assert client.post("/api/start", json={"api_key": "secret"}).status_code == 422
        assert client.post("/api/start", json={"allow_paid_api": True}).status_code == 422


def test_cross_origin_control_and_artifact_traversal(tmp_path):
    service = FakeService(tmp_path)
    (tmp_path / ".env").write_text("secret")
    (tmp_path / "result.json").write_text('{"status":"blocked"}')
    with TestClient(create_app(service)) as client:
        assert client.post("/api/reset", headers={"Origin": "https://untrusted.example"}).status_code == 403
        assert client.post("/api/reset", headers={"Origin": "http://testserver"}).status_code == 200
        assert client.get("/artifacts/%2e%2e/anything").status_code == 404
        assert client.get("/artifacts/.env").status_code == 404
        assert client.get("/artifacts/result.json").status_code == 200
        assert client.get("/api/status", headers={"Host": "untrusted.example"}).status_code == 400


def test_start_schema_excludes_environment_authorization_and_keys():
    with pytest.raises(ValueError):
        StartRequest(mode="benchmark", allow_paid_api=True)
    with pytest.raises(ValueError):
        StartRequest(seed=-1)


def test_dashboard_key_presence_is_boolean_and_nested_batch_records_are_linked(tmp_path, monkeypatch):
    import json
    from openocto.config import Settings

    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-key-must-stay-private")
    service = DashboardService(Settings(output_dir=tmp_path))
    status = service.status()
    assert status["api_key_configured"] is True
    assert "unit-test-key-must-stay-private" not in json.dumps(status)
    assert status["controllable"] is False
    nested = tmp_path / "benchmark-example" / "trials" / "trial-1000"
    nested.mkdir(parents=True)
    (nested / "result.json").write_text(json.dumps({"mode": "benchmark", "seed": 1000, "status": "blocked"}))
    (tmp_path / "benchmark-example" / "aggregate.json").write_text(json.dumps({"acceptance": "blocked_or_not_verified", "successes": 0}))
    external = tmp_path / "astra-isolated-20261028"
    external.mkdir()
    (external / "external-aggregate.json").write_text(json.dumps({
        "status": "success", "successes": 10, "scored_trials": 10,
        "title": "External GPT-6 Astra / Codex session", "official_api_benchmark": False}))
    entries = service.artifacts()
    assert len(entries) == 3
    assert any(e["report_url"] == "/artifacts/benchmark-example/trials/trial-1000/report.html" for e in entries)
    assert any(e["report_url"] == "/artifacts/benchmark-example/aggregate.html" for e in entries)
    batch = next(e for e in entries if e["mode"] == "external assistant batch")
    assert batch["report_url"] == "/artifacts/astra-isolated-20261028/external-aggregate.html"
    assert batch["operator"] == "External GPT-6 Astra / Codex session"
    assert batch["success"] == "10/10 scored"


def test_ui_records_distinguish_external_actor_from_configured_api_model(tmp_path):
    import json
    from openocto.config import Settings

    service = DashboardService(Settings(output_dir=tmp_path, model="gpt-6.1-sol"))
    run = tmp_path / "assistant-trial"
    run.mkdir()
    (run / "result.json").write_text(json.dumps({"mode": "assistant", "model": "codex-session/external",
                                                "external_operator_model": "gpt-6-astra", "status": "success"}))
    (run / "replay.rrd").write_bytes(b"fixture-only")
    entry = service.artifacts()[0]
    assert entry["operator"] == "External assistant (Codex) / gpt-6-astra"
    assert "gpt-6.1-sol" not in entry["operator"]
    assert entry["rerun_url"] == "/artifacts/assistant-trial/replay.rrd"


def test_external_observation_never_reuses_privileged_dashboard_state(tmp_path):
    from openocto.config import Settings

    service = DashboardService(Settings(output_dir=tmp_path, mode="assistant"))
    service._worker = SimpleNamespace(is_alive=lambda: True)
    service._state.update(mode="assistant", success=True, result={"privileged_evaluation": {"identity": "red"}})
    service._control = SimpleNamespace(bridge_observation=lambda: {
        "request_id": "visual-1", "awaiting_decision": True, "state": "waiting_for_operator",
        "robot": {"joint_pos": [0]*7, "object_positions": [[1, 2, 3]]},
        "feedback": {"grasp_detected": False, "success": True, "correct_mapping": "red to red"},
        "image": {"width": 640, "height": 480, "sha256": "a"*64, "segmentation_labels": [1]},
        "control_steps": 12, "privileged_evaluation": {"identity": "blue"}, "success": True,
    })
    public = service.observation()
    import json
    wire = json.dumps(public)
    for forbidden in ("privileged", "success", "correct_mapping", "object_positions", "segmentation_labels", "identity"):
        assert forbidden not in wire
    assert public["robot"] == {"joint_pos": [0]*7}
    assert public["feedback"] == {"grasp_detected": False}
    assert public["request_id"] == "visual-1"
    assert public["frame_url"] == "/api/frame.png?request_id=visual-1"


def test_external_action_routes_validate_request_and_do_not_return_scores(tmp_path):
    service = FakeService(tmp_path)
    service.observation = lambda: {"active": True, "request_id": "visual-1", "awaiting_decision": True}
    def submit(payload):
        if payload.request_id != "visual-1":
            raise ValueError("stale decision request")
        return {"accepted": True, "request_id": payload.request_id}
    service.submit_action = submit
    with TestClient(create_app(service)) as client:
        assert client.get("/api/observation").json()["request_id"] == "visual-1"
        valid = {"request_id": "visual-1", "operation": "observe", "explanation": "Inspect current scene"}
        assert client.post("/api/action", json=valid).json() == {"accepted": True, "request_id": "visual-1"}
        assert client.post("/api/action", json={**valid, "request_id": "stale"}).status_code == 409
        assert client.get("/api/frame.png?request_id=stale").status_code == 409
        assert client.post("/api/action", json={**valid, "success": True}).status_code == 422
        assert client.post("/api/action", json={**valid, "operation": "pick", "target": {"bbox": [-1,0,1,1], "point": [0,0]}}).status_code == 422
        assert client.post("/api/action", json=valid, headers={"Origin": "https://untrusted.example"}).status_code == 403


def test_external_submission_rejected_outside_active_assistant_mode(tmp_path):
    from openocto.config import Settings
    service = DashboardService(Settings(output_dir=tmp_path))
    with pytest.raises(ValueError, match="No active"):
        service.submit_action(AssistantAction(request_id="x", operation="observe", explanation="Observe"))


def test_scenario_discovery_and_selection_do_not_expose_factories(tmp_path):
    import json
    service = FakeService(tmp_path)
    with TestClient(create_app(service)) as client:
        scenarios = client.get("/api/scenarios").json()
        assert {scenario["id"] for scenario in scenarios} >= {"lab001", "lab002"}
        assert "world_factory" not in json.dumps(scenarios)
        assert "evaluator" not in json.dumps(scenarios)
        response = client.post("/api/start", json={"mode": "engineering", "scenario_id": "lab002"})
        assert response.status_code == 200
        assert service.started.scenario_id == "lab002"
        assert service.started.seed is None


def test_start_resolves_selected_scenario_defaults_without_carrying_lab001_budget(tmp_path, monkeypatch):
    from openocto.config import Settings
    from openocto.scenarios import get_scenario
    import openocto.ui.app as ui
    service = DashboardService(Settings(output_dir=tmp_path))
    captured = []
    service._run = lambda settings, batch: captured.append((settings, batch))
    monkeypatch.setattr(ui.threading, "Thread", lambda target, args=(), **kwargs:
                        SimpleNamespace(start=lambda: target(*args), is_alive=lambda: False))
    result = service.start(StartRequest(mode="engineering", scenario_id="lab002"))
    settings, batch = captured[0]
    assert settings.scenario_id == "lab002"
    assert settings.seed == 2000
    assert settings.control_step_budget == 12000
    assert settings.instruction == get_scenario("lab002").instruction
    assert result["scenario_id"] == "lab002"
    assert result["control_step_budget"] == 12000
    assert batch is False
    with pytest.raises(ValueError, match="fixed by lab002"):
        service.start(StartRequest(mode="benchmark", scenario_id="lab002", seed=1000))


def test_preview_uses_selected_scenario_factory_and_seed(tmp_path, monkeypatch):
    from dataclasses import replace
    import numpy as np
    from openocto.config import Settings
    from openocto.scenarios import get_scenario
    import openocto.ui.app as ui
    calls = []
    closed = []
    def world_factory(settings, render=True):
        calls.append((settings.scenario_id, settings.seed, render))
        return SimpleNamespace(render=lambda: np.zeros((12, 16, 3), dtype=np.uint8), close=lambda: closed.append(True))
    scenario = replace(get_scenario("lab002"), world_factory=world_factory)
    monkeypatch.setattr(ui, "get_scenario", lambda name: scenario if name == "lab002" else get_scenario(name))
    monkeypatch.setattr(ui.threading, "Thread", lambda target, args=(), **kwargs:
                        SimpleNamespace(start=lambda: target(*args), is_alive=lambda: False))
    service = DashboardService(Settings(output_dir=tmp_path))
    status = service.reset(scenario_id="lab002", seed=2001)
    assert calls == [("lab002", 2001, True)]
    assert closed == [True]
    assert status["scenario_id"] == "lab002"
    assert status["seed"] == 2001
    assert status["frame_version"] == 1
    assert service.frame_png().startswith(b"\x89PNG")


def test_custom_capability_passes_wire_validation_but_private_metadata_does_not(tmp_path):
    from openocto.config import Settings
    action = AssistantAction(request_id="x", operation="custom_fixture_skill", explanation="Contract fixture")
    assert action.operation == "custom_fixture_skill"
    with pytest.raises(ValueError):
        AssistantAction(request_id="x", operation="bad;command", explanation="Contract fixture")
    service = DashboardService(Settings(output_dir=tmp_path, mode="assistant"))
    service._worker = SimpleNamespace(is_alive=lambda: True)
    service._control = SimpleNamespace(bridge_observation=lambda: {
        "request_id": "fixture", "awaiting_decision": True, "scenario_id": "fixture",
        "scenario_revision": "v1", "policy_guidance": "Public guidance",
        "capabilities": [{"name": "custom_fixture_skill", "operation": "custom_fixture_skill",
                          "description": "Public skill", "evaluator_state": "PRIVATE_SENTINEL"}],
    })
    public = service.observation()
    assert public["scenario_id"] == "fixture"
    assert public["capabilities"][0]["operation"] == "custom_fixture_skill"
    assert "evaluator_state" not in public["capabilities"][0]


def test_pause_cancel_and_active_reset_guard_remain_scenario_independent(tmp_path):
    import threading
    from openocto.config import Settings
    service = DashboardService(Settings(output_dir=tmp_path, scenario_id="lab002"))
    service._worker = SimpleNamespace(is_alive=lambda: True)
    service._control = SimpleNamespace(paused=threading.Event(), cancelled=threading.Event())
    assert service.pause()["state"] == "paused"
    assert service._control.paused.is_set()
    assert service.resume()["state"] == "running"
    assert not service._control.paused.is_set()
    with pytest.raises(ValueError, match="Cancel"):
        service.reset(scenario_id="lab001")
    assert service.cancel()["state"] == "cancelling"
    assert service._control.cancelled.is_set()


def test_reload_config_restores_selected_preview_context_and_next_run(tmp_path, monkeypatch):
    import numpy as np
    from openocto.config import Settings
    from openocto.scenarios import get_scenario
    import openocto.ui.app as ui
    service = DashboardService(Settings(output_dir=tmp_path))
    captured = []
    service._run = lambda settings, batch: captured.append(settings)
    service._preview = lambda: service.on_frame(np.zeros((8, 8, 3), dtype=np.uint8), 0.)
    monkeypatch.setattr(ui.threading, "Thread", lambda target, args=(), **kwargs:
                        SimpleNamespace(start=lambda: target(*args), is_alive=lambda: False))
    with TestClient(create_app(service)) as client:
        assert client.get("/api/config").json()["scenario_id"] == "lab001"
        assert client.post("/api/reset", json={"scenario_id": "lab002", "seed": 2001}).status_code == 200
        # A page reload re-fetches this endpoint without recreating the service.
        assert client.get("/").status_code == 200
        config = client.get("/api/config").json()
        status = client.get("/api/status").json()
        assert config["scenario_id"] == status["scenario_id"] == "lab002"
        assert config["seed"] == status["seed"] == 2001
        assert config["control_step_budget"] == status["control_step_budget"] == 12000
        assert config["benchmark_instruction"] == get_scenario("lab002").instruction
        assert client.post("/api/start", json={"scenario_id": config["scenario_id"], "seed": config["seed"], "mode": "engineering"}).status_code == 200
        assert captured[0].scenario_id == "lab002"
        assert captured[0].seed == 2001


def test_frame_revision_stays_monotonic_when_polling_misses_reset_gap(tmp_path, monkeypatch):
    import numpy as np
    from openocto.config import Settings
    import openocto.ui.app as ui
    service = DashboardService(Settings(output_dir=tmp_path))
    service._preview = lambda: service.on_frame(np.zeros((8, 8, 3), dtype=np.uint8), 0.)
    monkeypatch.setattr(ui.threading, "Thread", lambda target, args=(), **kwargs:
                        SimpleNamespace(start=lambda: target(*args), is_alive=lambda: False))
    first = service.reset(scenario_id="lab001", seed=1000)
    second = service.reset(scenario_id="lab002", seed=2000)
    assert first["has_frame"] is True
    assert second["has_frame"] is True
    assert second["frame_version"] > first["frame_version"]
    # A reset that produces no frame must clear the image without recycling its revision.
    service._preview = lambda: None
    empty = service.reset(scenario_id="lab001", seed=1000)
    assert empty["has_frame"] is False
    assert empty["frame_version"] == second["frame_version"]
    assert service.frame_png() is None
    service.on_frame(np.ones((8, 8, 3), dtype=np.uint8), 0.)
    assert service.status()["frame_version"] > second["frame_version"]


def test_reset_and_restart_clear_previous_operator_measurements(tmp_path, monkeypatch):
    from openocto.config import Settings
    import openocto.ui.app as ui
    service = DashboardService(Settings(output_dir=tmp_path, scenario_id="lab003"))
    service._preview = lambda: None
    service._run = lambda *args: None
    monkeypatch.setattr(ui.threading, "Thread", lambda target, args=(), **kwargs:
                        SimpleNamespace(start=lambda: target(*args), is_alive=lambda: False))
    stale = dict(mode="assistant", external_decisions=4, external_waiting_seconds=70.,
                 external_operator_model="previous operator", high_level_attempts=7,
                 manipulation_attempts=4, recovery_actions=2, token_usage={"total_tokens":100},
                 backend_version="old backend", trial_index=3, trial_count=4)
    service._state.update(stale)
    reset = service.reset(scenario_id="lab002")
    assert reset["mode"] == "engineering"
    assert reset["external_operator_model"] is None
    for key in ("external_decisions", "external_waiting_seconds", "high_level_attempts",
                "manipulation_attempts", "recovery_actions"):
        assert reset[key] == 0
    for key in ("backend_version", "token_usage", "trial_index", "trial_count"):
        assert reset[key] is None
    service._state.update(stale)
    started = service.start(StartRequest(mode="engineering", scenario_id="lab002"))
    for key in ("external_decisions", "external_waiting_seconds", "high_level_attempts",
                "manipulation_attempts", "recovery_actions"):
        assert started[key] == 0
    for key in ("backend_version", "token_usage", "trial_index", "trial_count"):
        assert started[key] is None
