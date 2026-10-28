from __future__ import annotations

import json

import numpy as np
import pytest

from openocto.reporting import RunRecorder, aggregate_runs, verify_run
from openocto.reporting.recorder import sanitize


def test_artifacts_secret_redaction_integrity_and_html_escaping(tmp_path, monkeypatch):
    secret = "unit-test-only-private-credential"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    recorder = RunRecorder(tmp_path, {"mode": "engineering", "seed": 1000,
                                     "instruction": "<script>alert(1)</script>",
                                     "api_key": secret, "unexpected_private_field": secret})
    recorder.event("tool_call", {"api_key": secret, "message": f"oops {secret}", "input_tokens": 8,
                                 "nested": {"Authorization": "Bearer something-private"}})
    artifacts = recorder.finish({"status": "success", "success": True, "live_model": False})
    assert verify_run(artifacts["run_dir"])["valid"]
    text = "\n".join(path.read_text(encoding="utf-8") for path in recorder.path.iterdir() if path.is_file())
    assert secret not in text
    assert "Bearer something-private" not in text
    assert "unexpected_private_field" not in text
    assert '"input_tokens":8' in text
    assert "&lt;script&gt;" in (recorder.path / "report.html").read_text()
    assert "<script>alert(1)</script>" not in (recorder.path / "report.html").read_text()
    with (recorder.path / "events.jsonl").open("a") as stream:
        stream.write('{"forged": true}\n')
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_run(recorder.path)


def test_actual_frames_video_and_monotonic_time(tmp_path):
    recorder = RunRecorder(tmp_path, {"mode": "engineering", "seed": 1000})
    for index in range(4):
        pixels = np.zeros((32, 48, 3), dtype=np.uint8)
        pixels[:, :, index % 3] = 100 + index * 30
        recorder.frame(pixels, index * .05)
    with pytest.raises(ValueError, match="monotonic"):
        recorder.frame(pixels, .01)
    with pytest.raises(ValueError, match="uint8"):
        recorder.frame(pixels.astype(float), .2)
    result = recorder.finish({"status": "success", "success": True, "live_model": False})
    assert result["video"]
    assert (recorder.path / "video.mp4").stat().st_size > 100
    assert len(list(recorder.frames_dir.glob("*.png"))) == 4
    assert verify_run(recorder.path)["valid"]
    with pytest.raises(RuntimeError, match="finished"):
        recorder.event("bad", {})


def _record(tmp_path, seed, *, backend="mujoco", mode="benchmark", live=True, status="success", **overrides):
    from openocto.config import BENCHMARK_INSTRUCTION
    recorder = RunRecorder(tmp_path, {"mode": mode, "seed": seed, "model": "gpt-test",
                                     "instruction": BENCHMARK_INSTRUCTION})
    success = status == "success" if status in {"success", "task_failure", "budget_exhausted"} else None
    recorder.finish({"status": status, "success": success, "live_model": live,
                     "model_calls": 4 if live else 0, "successful_model_responses": 4 if live else 0,
                     "control_steps": 0 if status == "blocked" else 1000, "control_step_budget": 20000, "max_output_tokens": 4096,
                     "backend": backend, "backend_version": "1.0", "robot": "panda",
                     "task_instruction": BENCHMARK_INSTRUCTION, "decision_source": "openai-responses-api",
                     "physics_timestep_seconds": .005, "provenance": {"asset_sha256": "a" * 64, "source_sha256": "b" * 64},
                     "privileged_evaluation": {"success": success, "scoring_version": "lab001-stability-v2"},
                     **overrides})
    return recorder.path


def test_aggregate_requires_fixed_seeds_and_live_calls(tmp_path):
    paths = [_record(tmp_path / "runs", seed, live=False) for seed in range(1000, 1010)]
    summary = aggregate_runs(paths, tmp_path / "aggregate")
    assert summary["complete_fixed_seed_set"]
    assert summary["successes"] == 0
    assert summary["acceptance"] == "blocked_or_not_verified"
    assert summary["success_rate_all_ten"] is None
    assert summary["status"] == "blocked"


def test_aggregate_rejects_mixed_physics_and_exploratory_scores(tmp_path):
    paths = [_record(tmp_path / "runs", seed, backend="isaac" if seed == 1009 else "mujoco")
             for seed in range(1000, 1010)]
    paths.append(_record(tmp_path / "runs", 1000, mode="sandbox"))
    summary = aggregate_runs(paths, tmp_path / "aggregate")
    assert not summary["homogeneous_configuration"]
    assert summary["success_rate_scored"] is None
    assert summary["excluded_exploratory_or_engineering"] == 1
    assert summary["acceptance"] == "blocked_or_not_verified"


def test_aggregate_ten_live_failed_trials_are_failed_not_blocked(tmp_path):
    paths = [_record(tmp_path / "runs", seed, status="task_failure") for seed in range(1000, 1010)]
    summary = aggregate_runs(paths, tmp_path / "aggregate")
    assert summary["acceptance"] == "failed"
    assert summary["success_rate_all_ten"] == 0
    assert summary["scored_trials"] == 10
    assert summary["status"] == "task_failure"


@pytest.mark.parametrize("change", [
    {"provenance": {"asset_sha256": "different-assets"}},
    {"physics_timestep_seconds": .002},
    {"privileged_evaluation": {"success": True, "scoring_version": "provisional-v1"}},
    {"privileged_evaluation": {"success": True}},
    {"task_instruction": "A different task"},
    {"max_output_tokens": 8192},
    {"reasoning_effort": "high"},
    {"decision_source": "codex-session/external"},
])
def test_official_aggregate_uses_actual_runner_fields_for_compatibility(tmp_path, change):
    paths = [_record(tmp_path / "runs", seed, **(change if seed == 1009 else {})) for seed in range(1000, 1010)]
    summary = aggregate_runs(paths, tmp_path / "aggregate")
    assert summary["homogeneous_configuration"] is False
    assert summary["official_batch_complete"] is False
    assert summary["successes"] is None
    assert summary["success_rate_scored"] is None
    assert summary["validation_issues"]


def test_preflight_without_scorer_is_blocked_and_does_not_require_execution_metadata(tmp_path):
    paths = [_record(tmp_path / "runs", seed, live=False, status="blocked", privileged_evaluation=None,
                     provenance={}, physics_timestep_seconds=.005) for seed in range(1000, 1010)]
    summary = aggregate_runs(paths, tmp_path / "aggregate")
    assert summary["status"] == "blocked"
    assert summary["live_executed_trials"] == 0
    assert summary["validation_issues"] == []


def test_uniformly_wrong_official_task_is_rejected(tmp_path):
    paths = [_record(tmp_path / "runs", seed, task_instruction="Exploratory task") for seed in range(1000, 1010)]
    summary = aggregate_runs(paths, tmp_path / "aggregate")
    assert summary["homogeneous_configuration"] is False
    assert summary["official_batch_complete"] is False
    assert "fixed" in " ".join(summary["validation_issues"])


def test_independent_evaluator_contradiction_blocks_official_score(tmp_path):
    paths = [_record(tmp_path / "runs", seed, privileged_evaluation={"success": False, "scoring_version": "v2"})
             for seed in range(1000, 1010)]
    summary = aggregate_runs(paths, tmp_path / "aggregate")
    assert summary["successes"] is None
    assert summary["official_batch_complete"] is False


def test_technical_aborts_do_not_establish_completed_benchmark(tmp_path):
    paths = [_record(tmp_path / "runs", seed, status="technical_abort") for seed in range(1000, 1010)]
    summary = aggregate_runs(paths, tmp_path / "aggregate")
    assert summary["live_executed_trials"] == 10
    assert summary["scored_trials"] == 0
    assert summary["acceptance"] == "blocked_or_not_verified"
    assert summary["success_rate_all_ten"] is None
    assert summary["status"] == "technical_abort"


def test_external_assistant_success_is_excluded_from_official_api_benchmark(tmp_path):
    path = _record(tmp_path / "runs", 1000, mode="assistant", live=False)
    summary = aggregate_runs([path], tmp_path / "aggregate")
    assert summary["recorded_trials"] == 0
    assert summary["excluded_nonbenchmark"] == 1
    assert summary["official_batch_complete"] is False
    assert summary["acceptance"] == "blocked_or_not_verified"
    report = (path / "report.html").read_text()
    assert "External assistant experiment" in report
    assert "not an official OpenAI API benchmark" in report


def test_manifest_path_escape_and_nan_are_rejected_or_normalized(tmp_path):
    recorder = RunRecorder(tmp_path, {"mode": "engineering", "seed": 0})
    recorder.finish({"sample": float("nan")})
    assert json.loads((recorder.path / "result.json").read_text())["sample"] is None
    manifest = json.loads((recorder.path / "manifest.json").read_text())
    manifest["files"]["../../outside"] = "x"
    (recorder.path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="escapes"):
        verify_run(recorder.path)


def test_redaction_preserves_usage_counts():
    assert sanitize({"usage": {"input_tokens": 3, "output_tokens": 5}})["usage"]["input_tokens"] == 3
