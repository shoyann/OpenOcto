"""Synthetic records exercise report contracts, never physical/model evidence."""
import hashlib
import json

import pytest

from openocto.config import Settings
from openocto.reporting import RunRecorder, aggregate_external_runs, aggregate_runs
from openocto.scenarios import get_scenario
from openocto.physics_fingerprint import make_physics_fingerprint
from _physics_fixtures import fingerprint_fields, fingerprint_fixture


def recorded_fixture(root, scenario_id, seed, *, mode="benchmark", legacy=False, change=None):
    settings = Settings(scenario_id=scenario_id, seed=seed, mode=mode)
    scenario = get_scenario(scenario_id)
    record = {
        **settings.public_dict(), "scenario_id": scenario.id, "scenario_revision": scenario.revision,
        "scoring_version": scenario.scoring_version, "benchmark_protocol": scenario.protocol(settings),
        "scene_revision": scenario.revision, "status": "success", "success": True,
        "backend": "mujoco", "backend_version": "3.3.7", "robot": scenario.robot,
        "model": "codex-session/external" if mode == "assistant" else "gpt-contract-fixture",
        "external_operator_model": "test-external-operator", "live_model": mode == "benchmark",
        "decision_source": "codex-session/external" if mode == "assistant" else "openai-responses-api",
        "control_steps": 123, "external_decisions": 2, "external_waiting_seconds": 1.,
        "model_calls": 0 if mode == "assistant" else 2, "http_requests": 0 if mode == "assistant" else 2,
        "successful_model_responses": 0 if mode == "assistant" else 2,
        "simulated_seconds": .615, "wall_seconds": 2., "manipulation_attempts": 2,
        "recovery_actions": 0, "api_cost_usd": 0., "task_instruction": scenario.instruction,
        "physics_timestep_seconds": settings.physics_dt,
        "provenance": {"asset_sha256": "a" * 64, "source_sha256": "b" * 64},
        "privileged_evaluation": {"success": True, "scoring_version": scenario.scoring_version},
    }
    if legacy:
        for key in ("scenario_id", "scenario_revision", "scoring_version", "benchmark_protocol"):
            record.pop(key)
    else:
        record.update(fingerprint_fields(fingerprint_fixture(scenario.id, scenario.revision, scenario.scoring_version)))
    if change:
        change(record)
    recorder = RunRecorder(root, record)
    recorder.finish(record)
    return recorder.path


@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
def test_three_seed_scenario_protocol_and_generic_operator_are_preserved(tmp_path, mode, aggregate):
    paths = [recorded_fixture(tmp_path / "runs", "lab002", seed, mode=mode) for seed in (2000, 2001, 2002)]
    summary = aggregate(paths, tmp_path / "summary")
    assert summary["scenario_id"] == "lab002"
    assert summary["expected_seeds"] == [2000, 2001, 2002]
    assert summary["expected_trial_count"] == 3
    assert summary["success_rate_all_seeds"] == 1
    assert summary["success_rate_all_ten"] is None
    assert summary["successes"] == 3
    assert summary["homogeneous_scenario_protocol"] is True
    assert summary["legacy_protocol"] is False
    assert not summary["validation_issues"]


@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
def test_different_scenarios_cannot_be_pooled(tmp_path, mode, aggregate):
    paths = [recorded_fixture(tmp_path / "runs", "lab001", 1000, mode=mode),
             recorded_fixture(tmp_path / "runs", "lab002", 2000, mode=mode)]
    summary = aggregate(paths, tmp_path / "summary")
    assert summary["successes"] is None
    assert summary["success_rate_scored"] is None
    assert summary["homogeneous_scenario_protocol"] is False
    assert summary["validation_issues"]


@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
def test_legacy_results_remain_unchanged_and_do_not_pool_with_new_records(tmp_path, mode, aggregate):
    old = recorded_fixture(tmp_path / "runs", "lab001", 1000, mode=mode, legacy=True)
    new = recorded_fixture(tmp_path / "runs", "lab001", 1001, mode=mode)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in old.iterdir() if p.is_file()}
    summary = aggregate([old, new], tmp_path / "summary")
    assert summary["successes"] is None
    assert summary["homogeneous_scenario_protocol"] is False
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in old.iterdir() if p.is_file()}
    assert before == after
    assert "scenario_id" not in json.loads((old / "result.json").read_text())


@pytest.mark.parametrize("field,value", [("scenario_revision", "other-revision"),
                                         ("scoring_version", "other-score"),
                                         ("control_step_budget", 99)])
def test_top_level_metadata_must_agree_with_recorded_protocol(tmp_path, field, value):
    path = recorded_fixture(tmp_path / "runs", "lab002", 2000,
                            change=lambda r: r.update({field: value}))
    summary = aggregate_runs([path], tmp_path / "summary")
    assert summary["successes"] is None
    assert any("disagrees" in issue for issue in summary["validation_issues"])


@pytest.mark.parametrize("aggregate", [aggregate_runs, aggregate_external_runs])
def test_empty_scenario_batch_retains_requested_protocol(tmp_path, aggregate):
    scenario = get_scenario("lab002")
    protocol = scenario.protocol(Settings(scenario_id="lab002"))
    summary = aggregate([], tmp_path / "summary", protocol=protocol)
    assert summary["scenario_id"] == "lab002"
    assert summary["expected_seeds"] == [2000, 2001, 2002]
    assert summary["success"] is None
    assert summary["scored_trials"] == 0


def test_archived_protocol_does_not_depend_on_current_registry(tmp_path):
    def archive(record):
        record.update(scenario_id="archived-fixture", scenario_revision="archived-v7", scoring_version="archived-score-v3")
        record["benchmark_protocol"].update(scenario_id="archived-fixture", scenario_revision="archived-v7", scoring_version="archived-score-v3")
        record["privileged_evaluation"]["scoring_version"] = "archived-score-v3"
        configuration = record["physics_fingerprint"]["configuration"]
        configuration["scenario"].update(id="archived-fixture", revision="archived-v7", scoring_version="archived-score-v3")
        record.update(fingerprint_fields(make_physics_fingerprint(configuration)))
    paths = [recorded_fixture(tmp_path / "runs", "lab002", seed, change=archive) for seed in (2000, 2001, 2002)]
    with pytest.raises(ValueError, match="Unknown scenario"):
        get_scenario("archived-fixture")
    summary = aggregate_runs(paths, tmp_path / "summary")
    assert summary["scenario_id"] == "archived-fixture"
    assert summary["successes"] == 3


def test_requesting_a_different_protocol_rejects_the_batch(tmp_path):
    path = recorded_fixture(tmp_path / "runs", "lab002", 2000)
    scenario = get_scenario("lab001")
    summary = aggregate_runs([path], tmp_path / "summary", protocol=scenario.protocol(Settings()))
    assert summary["successes"] is None
    assert any("requested batch protocol" in issue for issue in summary["validation_issues"])


def test_trusted_public_scenario_snapshot_is_retained_in_artifacts(tmp_path):
    scenario = get_scenario("lab002")
    snapshot = scenario.public_dict()
    recorder = RunRecorder(tmp_path, {"mode": "engineering", "seed": 2000,
                                     "scenario_id": scenario.id, "scenario": snapshot})
    recorder.finish({"status": "cancelled", "success": None})
    for name in ("config.json", "result.json"):
        published = json.loads((recorder.path / name).read_text())["scenario"]
        assert published == snapshot
        assert published["requirements"] == list(scenario.requirements)
        assert published["safety_constraints"] == list(scenario.safety_constraints)
        assert published["capabilities"]
        assert not any("factory" in key or key == "evaluator" for key in published)


@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("changed_viewer", [True, None])
def test_viewer_initialization_configurations_cannot_be_pooled(tmp_path, mode, aggregate, legacy, changed_viewer):
    seeds = range(1000, 1010) if legacy else (2000, 2001, 2002)
    scenario_id = "lab001" if legacy else "lab002"

    def change(record):
        if changed_viewer is None:
            record.pop("viewer")
        else:
            record["viewer"] = changed_viewer

    paths = [recorded_fixture(tmp_path / "runs", scenario_id, seed, mode=mode, legacy=legacy,
                              change=change if seed == seeds[-1] else None) for seed in seeds]
    summary = aggregate(paths, tmp_path / "summary")
    assert summary["complete_fixed_seed_set"] is True
    assert summary["homogeneous_configuration"] is False
    assert summary["successes"] is None
    assert summary["success_rate_scored"] is None
    assert summary["success_rate_all_seeds"] is None
    assert any("viewer" in issue for issue in summary["validation_issues"])


@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
def test_legacy_viewer_unknown_remains_unknown_and_compatible(tmp_path, mode, aggregate):
    paths = [recorded_fixture(tmp_path / "runs", "lab001", seed, mode=mode, legacy=True,
                              change=lambda record: record.pop("viewer")) for seed in range(1000, 1010)]
    summary = aggregate(paths, tmp_path / "summary")
    assert summary["legacy_protocol"] is True
    assert summary["homogeneous_configuration"] is True
    assert summary["successes"] == 10
    assert all("viewer" not in json.loads((path / "result.json").read_text()) for path in paths)


def test_engineering_summary_rejects_mixed_viewer_without_rewriting_records(tmp_path):
    from scripts.validate_scenarios import engineering_compatibility

    paths = [recorded_fixture(tmp_path / "runs", "lab002", seed, mode="engineering") for seed in (2000, 2001, 2002)]
    records = [json.loads((path / "result.json").read_text()) for path in paths]
    assert engineering_compatibility(records)["successes"] == 3
    records[-1]["viewer"] = True
    unchanged = json.dumps(records, sort_keys=True)
    mixed = engineering_compatibility(records)
    assert mixed["homogeneous_configuration"] is False
    assert mixed["successes"] is None
    assert mixed["recorded_viewer_settings"] == [False, True]
    assert any("viewer" in issue for issue in mixed["validation_issues"])
    assert json.dumps(records, sort_keys=True) == unchanged
    assert all(json.loads((path / "result.json").read_text())["viewer"] is False for path in paths)
