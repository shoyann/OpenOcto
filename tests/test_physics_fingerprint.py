"""Real model snapshots plus synthetic aggregation records; no model API calls."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from types import CodeType, FunctionType

import pytest

from openocto.config import Settings
from openocto.embodiments.mujoco import MujocoEmbodiment
from openocto.physics_fingerprint import make_physics_fingerprint, validate_physics_fingerprint
from openocto.reporting import RunRecorder, aggregate_external_runs, aggregate_runs, verify_run
from openocto.reporting.protocol import physics_compatibility
from openocto.scenarios import get_scenario
from openocto.worlds.lab002 import RelocationWorld
from _physics_fixtures import fingerprint_fields
from test_scenario_reporting import recorded_fixture


def test_implementation_digest_keeps_comprehension_literals():
    from openocto.physics_fingerprint import semantic_implementation_digest

    def scorer(rows):
        return all(row["success"] for row in rows)

    constants = tuple(
        value.replace(co_consts=tuple("ignored" if item == "success" else item for item in value.co_consts))
        if isinstance(value, CodeType) else value
        for value in scorer.__code__.co_consts
    )
    changed = FunctionType(scorer.__code__.replace(co_consts=constants), scorer.__globals__)
    assert changed.__qualname__ == scorer.__qualname__
    assert semantic_implementation_digest(scorer) != semantic_implementation_digest(changed)


@pytest.fixture
def physical_snapshot():
    scenario = get_scenario("lab002")
    settings = Settings(scenario_id="lab002", mode="engineering")
    with RelocationWorld(seed=2000, render=False) as world:
        body = MujocoEmbodiment(settings, world=world, scenario=scenario)
        yield scenario, body, scenario.capture_physics_fingerprint(body)


@pytest.mark.parametrize("field", ["friction", "size"])
@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
def test_actual_scene_parameter_change_rejects_same_declared_revision(
    tmp_path, physical_snapshot, field, mode, aggregate,
):
    scenario, body, before = physical_snapshot
    # Alter the actual compiled model, not a claimed revision or a test hash.
    getattr(body.world.model.geom("block_body"), field)[0] *= 1.2
    after = scenario.capture_physics_fingerprint(body)
    assert before["configuration"]["scenario"] == after["configuration"]["scenario"]
    assert before["configuration"]["world"] != after["configuration"]["world"]
    assert before["sha256"] != after["sha256"]
    paths = [recorded_fixture(tmp_path / "runs", "lab002", seed, mode=mode,
                              change=lambda r, fingerprint=fp: r.update(fingerprint_fields(fingerprint)))
             for seed, fp in ((2000, before), (2001, after))]
    summary = aggregate(paths, tmp_path / "summary")
    assert summary["successes"] is None
    assert summary["success_rate_scored"] is None
    assert summary["homogeneous_physics_configuration"] is False
    assert any("incompatible physics" in issue for issue in summary["validation_issues"])


def test_snapshot_is_seed_and_step_invariant_and_excludes_reporting(physical_snapshot, monkeypatch):
    scenario, body, before = physical_snapshot
    body.world.reset(2001)
    body.world.step(body.world.plan_skill("observe")[0])
    monkeypatch.setattr(RunRecorder, "_report", lambda self, result: None)
    after = scenario.capture_physics_fingerprint(body)
    assert after == before
    assert validate_physics_fingerprint(before) == before["sha256"]


@pytest.mark.parametrize("change", ["grasp", "scorer_constant", "scorer_implementation"])
def test_controller_and_scorer_changes_invalidate_snapshot(physical_snapshot, monkeypatch, change):
    from openocto.worlds import lab002
    scenario, body, before = physical_snapshot
    if change == "grasp":
        body.world.grasp_profile = replace(body.world.grasp_profile, pick_surface_offset=.02)
    elif change == "scorer_constant":
        monkeypatch.setattr(lab002, "DESTINATION_HALF_SIZE", .09)
    else:
        original = RelocationWorld.evaluate

        def changed_score(self):
            result = original(self)
            result["success"] = False
            return result

        monkeypatch.setattr(RelocationWorld, "evaluate", changed_score)
    assert scenario.capture_physics_fingerprint(body)["sha256"] != before["sha256"]


@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
def test_new_snapshots_allow_reporting_only_full_source_changes(tmp_path, mode, aggregate):
    paths = [recorded_fixture(tmp_path / "runs", "lab002", seed, mode=mode,
                              change=lambda r, n=seed: r["provenance"].update(source_sha256=hashlib.sha256(str(n).encode()).hexdigest()))
             for seed in (2000, 2001, 2002)]
    summary = aggregate(paths, tmp_path / "summary")
    assert summary["successes"] == 3
    assert summary["physics_configuration_verified"] is True
    assert summary["physics_compatibility_basis"] == "recorded_physics"


@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
@pytest.mark.parametrize("change", ["missing", "changed_during_run"])
def test_unverified_modern_physics_never_pools(tmp_path, mode, aggregate, change):
    def alter(record):
        if change == "missing":
            for key in ("physics_fingerprint", "physics_configuration_unchanged", "physics_fingerprint_final_sha256"):
                record.pop(key)
        else:
            record["physics_configuration_unchanged"] = False

    path = recorded_fixture(tmp_path / "runs", "lab002", 2000, mode=mode, change=alter)
    original = (path / "result.json").read_bytes()
    summary = aggregate([path], tmp_path / "summary")
    assert summary["successes"] is None
    assert summary["physics_configuration_verified"] is False
    assert summary["validation_issues"]
    assert (path / "result.json").read_bytes() == original


@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
def test_malformed_snapshot_digest_cannot_be_aggregated(tmp_path, mode, aggregate):
    path = recorded_fixture(tmp_path / "runs", "lab002", 2000, mode=mode,
                            change=lambda r: r["physics_fingerprint"]["configuration"]["world"].update(tampered=True))
    with pytest.raises(ValueError, match="fingerprint"):
        verify_run(path)
    if mode == "benchmark":
        with pytest.raises(ValueError, match="fingerprint"):
            aggregate([path], tmp_path / "summary")
    else:
        summary = aggregate([path], tmp_path / "summary")
        assert summary["successes"] is None
        assert summary["invalid_artifacts"]


def test_config_result_disagreement_is_rejected_even_with_valid_digest(tmp_path):
    from _physics_fixtures import fingerprint_fixture
    before = fingerprint_fixture()
    different = deepcopy(before["configuration"])
    different["world"]["changed"] = True
    after = make_physics_fingerprint(different)
    recorder = RunRecorder(tmp_path, {"mode": "engineering", "seed": 2000, "physics_fingerprint": before})
    recorder.finish({"status": "success", "success": True, **fingerprint_fields(after)})
    with pytest.raises(ValueError, match="fingerprint"):
        verify_run(recorder.path)


@pytest.mark.parametrize("mode,aggregate", [("benchmark", aggregate_runs), ("assistant", aggregate_external_runs)])
@pytest.mark.parametrize("change", ["source", "missing_source"])
def test_historical_grouping_requires_exact_source_and_preserves_records(tmp_path, mode, aggregate, change):
    def alter(record):
        if change == "source":
            record["provenance"]["source_sha256"] = "c" * 64
        else:
            record["provenance"].pop("source_sha256")

    paths = [recorded_fixture(tmp_path / "runs", "lab001", seed, mode=mode, legacy=True,
                              change=alter if seed == 1001 else None) for seed in (1000, 1001)]
    original = [(path / "result.json").read_bytes() for path in paths]
    summary = aggregate(paths, tmp_path / "summary")
    assert summary["successes"] is None
    assert summary["physics_configuration_verified"] is False
    assert [(path / "result.json").read_bytes() for path in paths] == original
    assert all("physics_fingerprint" not in json.loads(row) for row in original)


def test_physics_gate_rejects_wrong_declared_identity_without_current_registry():
    from _physics_fixtures import fingerprint_fixture
    record = {"scenario_id": "unrelated", "control_steps": 10, **fingerprint_fields(fingerprint_fixture())}
    verdict = physics_compatibility([record])
    assert verdict["physics_configuration_verified"] is False
    assert "disagrees" in " ".join(verdict["physics_validation_issues"])
