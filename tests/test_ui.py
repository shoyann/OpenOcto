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
