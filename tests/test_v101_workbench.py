"""Release regressions for the API, dashboard and offline benchmark gate."""

import base64
import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from openocto.cli import main
from openocto.config import Settings
from openocto.reporting.recorder import aggregate_runs
from openocto.scenarios import get_scenario
from openocto.scenarios.base import ScenarioSpec
from openocto.scenes.presets import KITCHEN_MUG_SCENE
from openocto.ui.app import DashboardService, StartRequest, create_app
from test_perception import make_frame
from test_scenario_reporting import recorded_fixture


@pytest.mark.parametrize("provider,source", [
    ("anthropic", "anthropic-api"), ("gemini", "gemini-api"),
    ("openai", "openai-chat-api"), ("openai-chat", "openai-chat-api"),
    ("openrouter", "openrouter-api"), ("openai-compat", "openai-compat-api"),
    ("vla-http", "vla-http-api"),
])
def test_transport_specific_batch_is_excluded_from_official_results(tmp_path, provider, source):
    def update(record):
        record.update(provider=provider, decision_source=source)

    paths = [recorded_fixture(tmp_path, "lab002", seed, change=update) for seed in (2000, 2001, 2002)]
    result = aggregate_runs(paths, tmp_path / "batch", provider_batch=True)
    assert result["provider_batch_complete"] and result["success_rate_all_seeds"] == 1
    assert result["batch_kind"] == "provider" and not result["official_batch_complete"]
    assert result["decision_source"] == source
    rejected = aggregate_runs(paths, tmp_path / "official")
    assert not rejected["official_batch_complete"]
    assert rejected["success_rate_all_seeds"] is None


@pytest.mark.parametrize("mixed", [True, False])
def test_provider_mismatch_or_mixed_transport_rejects_pooling(tmp_path, mixed):
    def update(record):
        if mixed and record["seed"] == 2000:
            record.update(provider="openai", decision_source="openai-responses-api")
        else:
            record.update(provider="openai" if mixed else "gemini", decision_source="openai-chat-api")

    paths = [recorded_fixture(tmp_path, "lab002", seed, change=update) for seed in (2000, 2001, 2002)]
    result = aggregate_runs(paths, tmp_path / "batch", provider_batch=True)
    assert not result["provider_batch_complete"]
    assert result["success_rate_all_seeds"] is None and result["validation_issues"]


def test_provider_change_drops_inherited_endpoint_and_key(tmp_path, monkeypatch):
    service = DashboardService(Settings(output_dir=tmp_path, provider="openai-compat",
                                        api_base_url="http://localhost:8000", api_key_env="OLD_ENV"))
    monkeypatch.setattr(service, "_run", lambda *_: None)
    service.start(StartRequest(mode="benchmark", provider="anthropic", model="claude"))
    service._worker.join(2)
    assert service._selected_settings.api_base_url is None
    assert service._selected_settings.api_key_env is None
    with pytest.raises(ValueError, match="Custom URLs"):
        service.start(StartRequest(mode="benchmark", provider="gemini", api_base_url="http://localhost:8000"))


def test_battle_card_uses_independent_verdict_and_distinguishes_cancelled(tmp_path):
    a = recorded_fixture(tmp_path, "lab002", 2000,
                         change=lambda r: r["privileged_evaluation"].update(success=False))
    b = recorded_fixture(tmp_path, "lab002", 2001,
                         change=lambda r: r.update(status="cancelled", success=None, privileged_evaluation=None))
    client = TestClient(create_app(DashboardService(Settings(output_dir=tmp_path))))
    def card():
        response = client.post("/api/arena/battle-card", json={"run_key_a": a.name, "run_key_b": b.name})
        assert response.status_code == 200, response.text
        assert response.json()["comparable"] is False
        return client.get(response.json()["battle_url"]).text

    page = card()
    assert "UNVERIFIED" in page and "UNSCORED (cancelled)" in page
    assert "PASS" not in page and "FAIL" not in page and "Safety:" not in page
    assert "Comparison unverified" in page
    (b / "events.jsonl").write_text("broken")
    assert card().count("UNVERIFIED") == 2


def test_depth_follows_displayed_frame_and_rejects_stale_probes(tmp_path):
    service = DashboardService(Settings(output_dir=tmp_path))
    client = TestClient(create_app(service))
    point = {"point": [0.5, 0.5]}
    assert client.post("/api/probe-depth", json=point).status_code == 409
    for version, depth in enumerate([1.0, 0.9], 1):
        frame = make_frame()
        frame.depth[:] = depth
        service.on_rgbd(frame, version * 0.1)
        assert int(client.get("/api/frame.png").headers["X-Frame-Version"]) == version
        response = client.post("/api/probe-depth", json={**point, "frame_version": version})
        assert response.json()["depth_m"] == depth
        assert response.json()["frame_version"] == version
        assert client.post("/api/probe-depth", json={**point, "frame_version": version - 1}).status_code == 409
    service.on_frame(frame.rgb, 1.0)
    assert client.post("/api/probe-depth", json=point).status_code == 409
    service.on_rgbd(frame, 1.1)
    service.on_event("benchmark_progress", {"seed": 1001})
    assert client.get("/api/frame.png").status_code == 204
    assert client.post("/api/probe-depth", json=point).status_code == 409


def test_json_upload_persists_only_after_preview_and_protects_registry(tmp_path, monkeypatch):
    import openocto.scenarios as scenarios
    from openocto.scenarios import suites
    from openocto.scenes import compiler

    builtin = get_scenario("lab001")
    monkeypatch.setattr(scenarios, "_SCENARIOS", scenarios._SCENARIOS.copy())
    monkeypatch.setattr(suites, "SCENARIO_TAXONOMY", suites.SCENARIO_TAXONOMY.copy())
    monkeypatch.setattr(compiler, "_imported_scenes", compiler._imported_scenes.copy())
    client = TestClient(create_app(DashboardService(Settings(output_dir=tmp_path))))
    directory = tmp_path / "imported_scenes"
    bp = KITCHEN_MUG_SCENE.model_dump(mode="json", by_alias=True)
    bp["id"] = "lab001"
    assert client.post("/api/scenes/compose", json={"blueprint": bp}).status_code == 409
    assert get_scenario("lab001") is builtin
    assert not (directory / "lab001.scene.json").exists()

    bp["id"] = "test_upload_101"
    monkeypatch.setattr(ScenarioSpec, "create_world", lambda *a, **kw: SimpleNamespace(
        observe_multiview=lambda: {"front_iso": np.zeros((8, 8, 3), dtype=np.uint8)}, close=lambda: None))
    response = client.post("/api/scenes/import-upload", json={
        "filename": "test_upload_101.scene.json",
        "content_base64": base64.b64encode(json.dumps(bp).encode()).decode(),
    })
    assert response.status_code == 200, response.text
    old_spec = get_scenario(bp["id"])
    path = Path(response.json()["blueprint_path"])
    assert path.is_file() and json.loads(path.read_text())["id"] == bp["id"]
    preview = directory / "test_upload_101_front_iso.png"
    original = (path.read_bytes(), preview.read_bytes())

    def fail(*args, **kwargs):
        raise RuntimeError("preview failed")

    monkeypatch.setattr(ScenarioSpec, "create_world", fail)
    bp["name"] = "Unpublished edit"
    response = client.post("/api/scenes/compose", json={"blueprint": bp})
    assert response.status_code == 409 and "preview failed" in response.text
    assert get_scenario(bp["id"]) is old_spec
    assert original == (path.read_bytes(), preview.read_bytes())


@pytest.mark.parametrize("models,limit,expected", [
    ("engineering, openai:gpt-5.4", "0.000001", 2),
    ("engineering, openai:gpt-5.4", "100", 0),
    ("engineering, openai:unknown-model", "100", 2),
    ("engineering", "0.01", 0),
])
def test_offline_budget_gate_checks_all_models(monkeypatch, capsys, models, limit, expected):
    monkeypatch.setattr(sys, "argv", ["openocto", "suite", "--dry-run", "--models", models, "--max-usd", limit])
    assert main() == expected
    estimate = json.loads(capsys.readouterr().out)
    assert len(estimate["models"]) == len(models.split(","))
    assert estimate["pricing_known"] == ("unknown" not in models)
    assert estimate["workers"] == 1


def test_manual_gate_passes_user_input_as_data():
    workflow = (Path(__file__).parents[1] / ".github/workflows/benchmark-gate.yml").read_text()
    assert "MODEL_LIST: ${{ inputs.models }}" in workflow
    assert '--models "$MODEL_LIST" --max-usd "$USD_LIMIT"' in workflow
    assert "--dry-run" in workflow


@pytest.mark.physics
@pytest.mark.rendering
def test_cli_import_reload_preserves_blueprint_directory(tmp_path, monkeypatch, capsys):
    import openocto.scenarios as scenarios
    from openocto.scenarios import suites
    from openocto.scenes import compiler

    monkeypatch.setattr(scenarios, "_SCENARIOS", scenarios._SCENARIOS.copy())
    monkeypatch.setattr(suites, "SCENARIO_TAXONOMY", suites.SCENARIO_TAXONOMY.copy())
    monkeypatch.setattr(compiler, "_imported_scenes", compiler._imported_scenes.copy())
    bp = KITCHEN_MUG_SCENE.model_copy(update={"id": "scene_v101_reloaded"})
    path = tmp_path / "user blueprint.scene.json"
    path.write_text(bp.model_dump_json(by_alias=True), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["openocto", "import-scene", str(path)])
    assert main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["blueprint_path"] == str(path)
    invocation = shlex.split(output["run_command"])
    assert invocation == ["openocto", "--scene", str(path), "serve", "--scenario", bp.id]
    monkeypatch.setattr(sys, "argv", invocation[:3] + ["scenarios"])
    assert main() == 0
    assert bp.id in {s["id"] for s in json.loads(capsys.readouterr().out)}


def test_mismatched_applied_perturbation_is_not_poolable(tmp_path):
    def update(record):
        record.update(requested_perturbation_profile="nominal", applied_perturbation_profile="physics_drift")
    run = recorded_fixture(tmp_path, "lab002", 2000, change=update)
    result = aggregate_runs([run], tmp_path / "summary")
    assert not result["homogeneous_configuration"]
    assert "applied perturbation" in str(result["validation_issues"])


@pytest.mark.rendering
@pytest.mark.physics
def test_provider_batch_native_scores_and_shared_budget(tmp_path, monkeypatch):
    from openocto.evaluation.runner import run_benchmark
    from openocto.evaluation.scoring import ScenarioScorer

    calls = []
    score_log = tmp_path / "native-scores.jsonl"
    original = ScenarioScorer.__call__

    def capture(self, record, target):
        score = original(self, record, target)
        # Keep the scorer closure immutable throughout the physical trial.
        with score_log.open("a", encoding="utf-8") as log:
            print(json.dumps([record.metadata["decision_source"], score.metadata["official_api_benchmark"]]), file=log)
        return score

    def offline(self, request, **kwargs):
        calls.append(request.url.path)
        finish = {"name": "finish", "arguments": json.dumps({"explanation": "Stop for offline scoring"})}
        return httpx.Response(200, request=request, json={
            "choices": [{"message": {"content": None, "tool_calls": [
                {"id": "offline", "type": "function", "function": finish},
            ]}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.01},
        })

    monkeypatch.setattr(httpx.Client, "send", offline)
    monkeypatch.setattr(ScenarioScorer, "__call__", capture)
    settings = Settings(mode="benchmark", scenario_id="lab002", provider="openai-compat", model="gpt-5.4",
                        api_base_url="http://127.0.0.1:8000/v1", output_dir=tmp_path, allow_paid_api=False,
                        control_step_budget=500, render_width=240, render_height=180, max_usd_budget=2)
    result = run_benchmark(settings)
    assert calls == ["/v1/chat/completions"] * 3
    assert [json.loads(line) for line in score_log.read_text().splitlines()] == [["openai-compat-api", False]] * 3
    assert result["provider_batch_complete"] and not result["official_batch_complete"]
    assert result["scored_trials"] == 3 and result["successes"] == 0
    assert result["spent_estimated_usd"] == pytest.approx(0.03)
    trials = sorted(json.loads(p.read_text())["max_usd_budget"] for p in tmp_path.rglob("result.json"))
    assert trials == pytest.approx([1.98, 1.99, 2.0])
