"""Tests for leaderboard statistics, proof bundles, SFT/DPO/LeRobot exporters, MCP, Suite API, and CLI."""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
import pyarrow.parquet as pq
import pytest

from openocto import cli
from openocto.analytics import (
    build_leaderboard,
    classify_failure,
    export_evidence_bundle,
    export_leaderboard,
    pairwise_significance,
    verify_evidence_bundle,
    wilson_ci,
)
from openocto.config import Settings
from openocto.datasets import export_dpo_dataset, export_lerobot_dataset, export_sft_dataset
from openocto.evaluation.suite import ModelSpec, SuiteConfig, estimate_suite
from openocto.mcp import OpenOctoMCPServer
from openocto.reporting import RunRecorder
from openocto.scenarios import get_scenario
from openocto.ui.app import DashboardService, create_app
from _physics_fixtures import fingerprint_fields, fingerprint_fixture


def _make_verified_trial(
    root: Path,
    scenario_id: str,
    seed: int,
    *,
    mode: str = "benchmark",
    model: str = "gpt-5.4",
    provider: str = "openai",
    success: bool = True,
    cost: float = 0.02,
    extra_eval: dict | None = None,
) -> Path:
    spec = get_scenario(scenario_id)
    settings = Settings(scenario_id=scenario_id, seed=seed, mode=mode, model=model, provider=provider)
    fp = fingerprint_fixture(spec.id, spec.revision, spec.scoring_version)
    cfg = {
        **settings.public_dict(),
        "scenario_id": spec.id,
        "scenario_revision": spec.revision,
        "scoring_version": spec.scoring_version,
        "benchmark_protocol": spec.protocol(settings),
        "scene_revision": spec.revision,
        "provenance": {"asset_sha256": "a" * 64, "source_sha256": "b" * 64},
        "physics_fingerprint": fp,
    }
    rec = RunRecorder(root, cfg)
    import numpy as np

    rec.frame(np.zeros((16, 16, 3), dtype=np.uint8), 0.0)
    rec.event("observation", {"simulated_seconds": 0.0, "robot": {"joint_pos": [0.0] * 7, "eef_pos": [0.4, 0.0, 0.3], "gripper": [1.0]}, "feedback": {}, "control_steps": 0})
    rec.event("visual_grounding", {"control_steps": 0, "target": {"bbox": [0.2, 0.2, 0.4, 0.4], "point": [0.3, 0.3]}, "measured_depth_metres": 1.75, "pixel": [100, 100], "confidence": 0.96, "estimated_world_position": [0.4, 0.0, 0.05]})
    rec.event("tool_call", {"operation": "pick", "arguments": {"explanation": "Pick block", "target": {"bbox": [0.2, 0.2, 0.4, 0.4], "point": [0.3, 0.3]}}, "planned_control_steps": 3})
    for step in range(3):
        rec.event("control_step", {"robot_before": {"joint_pos": [step * .01] * 7, "eef_pos": [0.4, 0., 0.3], "gripper": [1.]},
                                   "state_time_before": step * .005, "step": step + 1, "simulated_seconds": (step + 1) * 0.005, "action": [0.4, 0.0, 0.1, 0.0], "operation": "pick", "skill_end": step == 2})
    rec.event("tool_result", {"operation": "pick", "feedback": {"operation": "pick", "code": "grasp_detected" if success else "empty_gripper"}})
    metrics = {
        **cfg,
        "status": "success" if success else "task_failure",
        "success": success,
        "termination_reason": "independent_success" if success else "agent_finished",
        "backend": "mujoco",
        "backend_version": "3.3.7",
        "robot": spec.robot,
        "provider": provider,
        "model": model,
        "live_model": mode == "benchmark",
        "decision_source": "openai-responses-api" if provider == "openai" else f"{provider}-api",
        "control_steps": 3,
        "model_calls": 2,
        "http_requests": 2,
        "successful_model_responses": 2,
        "simulated_seconds": 0.015,
        "wall_seconds": 1.2,
        "inference_seconds": 0.6,
        "estimated_cost_usd": cost,
        "api_cost_usd": None,
        "task_instruction": spec.instruction,
        "physics_timestep_seconds": settings.physics_dt,
        **fingerprint_fields(fp),
        "privileged_evaluation": {"success": success, "scoring_version": spec.scoring_version, "progress_score": 1.0 if success else 0.3, **(extra_eval or {})},
    }
    rec.finish(metrics)
    return rec.path


def test_leaderboard_pareto_significance_static_export_and_proof_bundles(tmp_path):
    runs = tmp_path / "runs"
    p1 = _make_verified_trial(runs, "lab002", 2000, model="gpt-5.4", provider="openai", success=True, cost=0.05)
    p2 = _make_verified_trial(runs, "lab002", 2001, model="gpt-5.4", provider="openai", success=True, cost=0.05)
    p3 = _make_verified_trial(runs, "lab002", 2000, model="gemini-2.5-flash", provider="gemini", success=True, cost=0.004)
    p4 = _make_verified_trial(runs, "lab002", 2001, model="gemini-2.5-flash", provider="gemini", success=False, cost=0.004)

    lo, hi = wilson_ci(8, 10)
    assert 0.4 < lo < 0.8 < hi < 1.0
    sig = pairwise_significance(
        [{"scenario_id": "lab002", "seed": i, "perturbation_profile": "nominal", "physics_fingerprint_sha256": "a" * 64, "success": True} for i in range(6)],
        [{"scenario_id": "lab002", "seed": i, "perturbation_profile": "nominal", "physics_fingerprint_sha256": "a" * 64, "success": False} for i in range(6)],
    )
    assert sig["matched_trials"] == 6 and sig["significant_at_0_05"] is True

    board = build_leaderboard(runs)
    assert board["verified_trial_count"] == 4
    assert len(board["entries"]) == 2
    assert board["entries"][0]["model"] == "gpt-5.4"
    assert board["entries"][0]["pareto_cost_optimal"] is True
    assert any(e["model"] == "gemini-2.5-flash" and e["pareto_cost_optimal"] for e in board["entries"])

    exported = export_leaderboard(runs, tmp_path / "lb_out")
    assert Path(exported["html_path"]).is_file()
    assert "<svg" in Path(exported["badge_path"]).read_text(encoding="utf-8")

    # Tamper-evident proof bundle export & verify
    bundle = export_evidence_bundle([p1, p2, p3, p4], tmp_path / "proof.zip")
    ver = verify_evidence_bundle(bundle["bundle_path"])
    assert ver["valid"] is True and ver["trial_count"] == 4

    # Corrupt 1 byte inside bundle -> verification MUST fail
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(bundle["bundle_path"], "r") as zin, zipfile.ZipFile(tampered, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith("result.json"):
                data = data + b" "
            zout.writestr(item, data)
    with pytest.raises(ValueError, match="integrity violation|hash mismatch"):
        verify_evidence_bundle(tampered)


def test_dataset_exporters_sft_dpo_and_lerobot_parquet(tmp_path):
    runs = tmp_path / "runs"
    _make_verified_trial(runs, "lab002", 2000, model="gpt-5.4", provider="openai", success=True)
    _make_verified_trial(runs, "lab002", 2000, model="gemini-2.5-flash", provider="gemini", success=False)

    sft = export_sft_dataset(runs, tmp_path / "sft.jsonl")
    assert sft["exported_runs"] == 1 and sft["exported_examples"] == 1
    sft_row = json.loads(Path(sft["output_path"]).read_text(encoding="utf-8").splitlines()[0])
    assert sft_row["schema"] == "openocto-sft-v1" and sft_row["messages"][1]["tool_call"]["name"] == "pick"

    dpo = export_dpo_dataset(runs, tmp_path / "dpo.jsonl")
    assert dpo["exported_pairs"] == 1 and dpo["matched_buckets"] == 1
    dpo_row = json.loads(Path(dpo["output_path"]).read_text(encoding="utf-8").splitlines()[0])
    assert dpo_row["chosen"]["model"] == "gpt-5.4" and dpo_row["rejected"]["model"] == "gemini-2.5-flash"

    lerobot = export_lerobot_dataset(runs, tmp_path / "lerobot")
    assert lerobot["total_episodes"] == 1 and lerobot["total_frames"] == 3
    table = pq.read_table(tmp_path / "lerobot" / "data" / "chunk-000" / "episode_000000.parquet")
    assert table.num_rows == 3 and "action" in table.column_names and "observation.state" in table.column_names


def test_mcp_server_protocol_and_leakage_rejection(monkeypatch):
    srv = OpenOctoMCPServer("http://127.0.0.1:8765")
    init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "openocto-mcp"
    tools = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert {t["name"] for t in tools["result"]["tools"]} >= {"openocto_list_scenarios", "openocto_get_observation", "openocto_execute_action"}
    listed = srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "openocto_list_scenarios", "arguments": {}}})
    payload = json.loads(listed["result"]["content"][0]["text"])
    assert len(payload["scenarios"]) >= 8 and len(payload["suites"]) >= 5

    # Mock observation with image and verify native MCP image block
    monkeypatch.setattr(srv, "_http_json", lambda path, body=None: {"active": True, "awaiting_decision": True, "request_id": "req1", "frame_url": "/api/frame.png?request_id=req1"})
    monkeypatch.setattr(srv, "_http_bytes", lambda path: b"\x89PNG\r\n\x1a\nFAKE")
    obs = srv.handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "openocto_get_observation", "arguments": {}}})
    assert obs["result"]["content"][1]["type"] == "image" and obs["result"]["content"][1]["mimeType"] == "image/png"

    # Prohibited evaluator field MUST be rejected
    monkeypatch.setattr(srv, "_http_json", lambda path, body=None: {"active": True, "awaiting_decision": True, "success": True})
    leaked = srv.handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "openocto_get_observation", "arguments": {}}})
    assert "error" in leaked and "prohibited" in leaked["error"]["message"].lower()


def test_suite_dry_run_api_endpoints_and_cli_subcommands(tmp_path, monkeypatch, capsys):
    runs = tmp_path / "runs"
    t1 = _make_verified_trial(runs, "lab002", 2000, model="gpt-5.4", provider="openai", success=True)

    est = estimate_suite(
        SuiteConfig(
            suite_id="openocto-quick-v1",
            models=(ModelSpec("gpt-5.4", "openai"), ModelSpec("claude-sonnet-4-6", "anthropic")),
            max_usd_budget=2.0,
        )
    )
    assert est["total_trials"] == 8 and est["estimated_total_usd"] > 0

    service = DashboardService(Settings(output_dir=runs))
    service._preview = lambda: None
    with TestClient(create_app(service)) as client:
        assert client.get("/api/suites").status_code == 200
        lb = client.get("/api/leaderboard").json()
        assert lb["verified_trial_count"] == 1
        est_resp = client.post("/api/suite/estimate", json={"suite_id": "openocto-quick-v1", "models": ["engineering", "openai:gpt-5.4"]})
        assert est_resp.status_code == 200 and est_resp.json()["total_trials"] == 8
        exp_lb = client.post("/api/leaderboard/export")
        assert exp_lb.status_code == 200 and exp_lb.json()["badge_url"].endswith("badge.svg")
        exp_ds = client.post("/api/datasets/export", json={"format": "sft"})
        assert exp_ds.status_code == 200 and exp_ds.json()["exported_examples"] == 1
        cert = client.post("/api/bundle/certify", json={"run_keys": [t1.name]})
        assert cert.status_code == 200 and cert.json()["trial_count"] == 1
        assert client.get(cert.json()["download_url"]).status_code == 200
        # Cross-origin blocked on new mutating endpoints too
        assert client.post("/api/leaderboard/export", headers={"Origin": "https://evil.example"}).status_code == 403

    monkeypatch.setattr("sys.argv", ["openocto", "suites"])
    assert cli.main() == 0
    assert "openocto-core-v1" in capsys.readouterr().out

    monkeypatch.setattr("sys.argv", ["openocto", "suite", "--suite", "openocto-quick-v1", "--model", "openai:gpt-5.4", "--dry-run"])
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)["total_trials"] == 4


def test_failure_classifier_taxonomy_coverage():
    assert classify_failure({"status": "budget_exhausted", "success": False}).primary_category == "budget_exhausted"
    assert classify_failure({"status": "safety_abort", "success": None}).primary_category == "safety_abort"
    assert classify_failure({"status": "technical_abort", "success": None, "termination_reason": "usd_budget_cap_reached"}).primary_category == "usd_budget_abort"
    assert classify_failure({"status": "task_failure", "success": False, "privileged_evaluation": {"blocker_cleared": False}}).primary_category == "blocker_not_cleared"
