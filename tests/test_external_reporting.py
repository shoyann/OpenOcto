from __future__ import annotations

import json
import hashlib

import pytest

from openocto.reporting import RunRecorder, aggregate_external_runs, aggregate_runs


def _trial(root, seed, *, status="success", **overrides):
    config = {"mode": "assistant", "seed": seed, "model": "codex-session/external",
              "external_operator_model": "gpt-6-astra", "physics_dt": .005, "control_step_budget": 20000,
              "instruction": "Identify the red and blue sample vials and place each into the tray matching its color.",
              "scene_revision": "lab001-v0.1", "render_width": 640, "render_height": 480, "max_no_progress_calls": 12}
    recorder = RunRecorder(root, config)
    metrics = {"status": status, "success": status == "success" if status in {"success", "task_failure", "budget_exhausted"} else None,
               "termination_reason": status, "backend": "mujoco", "backend_version": "3.3.7", "robot": "panda",
               "decision_source": "codex-session/external", "external_decisions": 5, "control_steps": 8000,
               "external_waiting_seconds": 20.0, "simulated_seconds": 40., "wall_seconds": 70.,
               "model_calls": 0, "http_requests": 0, "successful_model_responses": 0, "api_cost_usd": 0.,
               "manipulation_attempts": 4, "recovery_actions": 0, "live_model": False,
               "provenance": {"source_sha256": "b" * 64, "asset_sha256": "a" * 64},
               "privileged_evaluation": {"scoring_version": "lab001-stability-v2",
                                         "success": status == "success"}, **overrides}
    recorder.finish(metrics)
    return recorder.path


def test_ten_external_trials_have_measured_totals_and_no_api_acceptance(tmp_path):
    paths = [_trial(tmp_path / "runs", seed, status="budget_exhausted" if seed == 1008 else "task_failure" if seed == 1009 else "success")
             for seed in range(1000, 1010)]
    summary = aggregate_external_runs(paths, tmp_path / "summary")
    assert summary["complete_external_batch"] is True
    assert summary["successes"] == 8
    assert summary["success_rate_all_ten"] == .8
    assert summary["totals"]["external_decisions"] == 50
    assert summary["totals"]["control_steps"] == 80000
    assert summary["totals"]["external_waiting_seconds"] == 200
    assert summary["totals"]["model_calls"] == 0
    assert summary["official_api_benchmark"] is False
    assert summary["v0_1_api_acceptance"] == "not_established_by_external_trials"
    assert summary["zero_api_calls_verified"] is True
    assert summary["integrity_reconciliations"] == []
    assert summary["homogeneous_scoring_version"] is True
    assert summary["scoring_version"] == "lab001-stability-v2"
    assert len({r["source_sha256"] for r in summary["trials"]}) == 1
    assert summary["physics_compatibility_basis"] == "legacy_source"
    assert summary["physics_configuration_verified"] is False
    html = (tmp_path / "summary/external-aggregate.html").read_text()
    assert "External GPT-6 Astra / Codex session" in html
    assert "excluded from the official OpenAI API benchmark" in html
    assert "Trial report" in html
    official = aggregate_runs(paths, tmp_path / "official")
    assert official["recorded_trials"] == 0
    assert official["excluded_nonbenchmark"] == 10


def test_missing_and_cancelled_trials_are_not_inferred_as_task_failures(tmp_path):
    paths = [_trial(tmp_path / "runs", 1000), _trial(tmp_path / "runs", 1001, status="cancelled")]
    summary = aggregate_external_runs(paths, tmp_path / "summary")
    assert summary["status"] == "cancelled"
    assert summary["successes"] == 1
    assert summary["scored_trials"] == 1
    assert summary["success_rate_all_ten"] is None
    assert summary["missing_seeds"] == list(range(1002, 1010))
    assert summary["outcome_counts"] == {"cancelled": 1, "success": 1}


@pytest.mark.parametrize("change", [
    {"backend": "isaac"}, {"external_operator_model": "different-model"},
    {"model_calls": 1}, {"physics_dt": .002},
    {"provenance": {"source_sha256": "different", "asset_sha256": "different-assets"}},
])
def test_mixed_or_nonzero_api_runs_are_not_pooled(tmp_path, change):
    paths = [_trial(tmp_path / "runs", 1000), _trial(tmp_path / "runs", 1001, **change)]
    summary = aggregate_external_runs(paths, tmp_path / "summary")
    assert summary["status"] == "technical_abort"
    assert summary["totals"] is None
    assert summary["successes"] is None
    assert summary["validation_issues"]


def test_duplicate_seeds_are_rejected_and_failed_scores_preserved(tmp_path):
    paths = [_trial(tmp_path / "runs", 1000, status="task_failure"), _trial(tmp_path / "runs", 1000)]
    summary = aggregate_external_runs(paths, tmp_path / "summary")
    assert summary["duplicate_seeds"] == [1000]
    assert summary["complete_fixed_seed_set"] is False
    assert [r["status"] for r in summary["trials"]] == ["task_failure", "success"]
    assert summary["success_rate_all_ten"] is None


def test_corrupt_artifact_is_explicitly_invalid(tmp_path):
    path = _trial(tmp_path / "runs", 1000)
    with (path / "result.json").open("a") as stream:
        stream.write(" ")
    summary = aggregate_external_runs([path], tmp_path / "summary")
    assert summary["status"] == "technical_abort"
    assert summary["recorded_trials"] == 0
    assert len(summary["invalid_artifacts"]) == 1
    assert summary["invalid_artifacts"][0]["status"] == "artifact_invalid"
    assert json.loads((tmp_path / "summary/external-aggregate.json").read_text())["missing_seeds"] == list(range(1000, 1010))


def test_empty_external_report_does_not_claim_zero_cost_or_success(tmp_path):
    summary = aggregate_external_runs([], tmp_path / "summary")
    assert summary["status"] == "incomplete"
    assert summary["totals"] is None
    assert summary["successes"] is None
    assert summary["zero_api_calls_verified"] is False


def test_ten_measured_failures_are_complete_external_failure(tmp_path):
    paths = [_trial(tmp_path / "runs", seed, status="task_failure") for seed in range(1000, 1010)]
    summary = aggregate_external_runs(paths, tmp_path / "summary")
    assert summary["status"] == "task_failure"
    assert summary["complete_external_batch"] is True
    assert summary["success_rate_all_ten"] == 0


@pytest.mark.parametrize("evaluation", [
    {"scoring_version": "lab001-provisional-v1"}, {}, {"scoring_version": ""},
    {"scoring_version": "   "}, None,
])
def test_mixed_or_missing_independent_scorer_versions_are_not_pooled(tmp_path, evaluation):
    paths = [_trial(tmp_path / "runs", 1000),
             _trial(tmp_path / "runs", 1001, privileged_evaluation=evaluation)]
    summary = aggregate_external_runs(paths, tmp_path / "summary")
    assert summary["status"] == "technical_abort"
    assert summary["homogeneous_scoring_version"] is False
    assert summary["homogeneous_configuration"] is False
    assert summary["scoring_version"] is None
    assert summary["totals"] is None
    assert summary["successes"] is None
    assert any("scoring version" in issue for issue in summary["validation_issues"])
    assert [trial["status"] for trial in summary["trials"]] == ["success", "success"]


def test_manifest_finalization_audit_is_visible_in_external_report(tmp_path):
    path = _trial(tmp_path / "runs", 1000)
    manifest_path = path / "manifest.json"
    original = manifest_path.read_bytes()
    (path / "manifest.original.json").write_bytes(original)
    audit_path = path / "rerun-finalization-audit.json"
    audit_path.write_text(json.dumps({"scope": "test fixture for optional audit disclosure", "original_manifest": "manifest.original.json"}))
    manifest = json.loads(original)
    manifest["files"]["manifest.original.json"] = hashlib.sha256(original).hexdigest()
    manifest["files"][audit_path.name] = hashlib.sha256(audit_path.read_bytes()).hexdigest()
    manifest["finalization_audit"] = audit_path.name
    manifest_path.write_text(json.dumps(manifest))
    summary = aggregate_external_runs([path], tmp_path / "summary")
    assert len(summary["integrity_reconciliations"]) == 1
    assert summary["integrity_reconciliations"][0]["seed"] == 1000
    assert summary["trials"][0]["finalization_audit"].endswith("rerun-finalization-audit.json")
    report = (tmp_path / "summary/external-aggregate.html").read_text()
    assert "Integrity disclosure" in report
    assert "preserved original manifests" in report
    assert "Seed 1000: Rerun finalization audit" in report
    assert "Finalization audit</a>" in report
