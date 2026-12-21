"""Read-only workbench evidence, security and compatibility contracts; no API calls."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json

from fastapi.testclient import TestClient
import pytest

from openocto.config import Settings
from openocto.physics_fingerprint import make_physics_fingerprint
from openocto.reporting.inspection import compare_runs, inspect_run
from openocto.ui.app import DashboardService, StartRequest, create_app
from _physics_fixtures import fingerprint_fields
from test_scenario_reporting import recorded_fixture
from test_ui import FakeService


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def test_inspection_verifies_manifest_and_preserves_originals(tmp_path):
    path = recorded_fixture(tmp_path, "lab002", 2000)
    before = hashes(tmp_path)
    row = inspect_run(tmp_path, path.name)
    assert row["verification"]["valid"]
    assert row["physics"]["physics_configuration_verified"]
    assert row["artifacts"]["config.json"].endswith("/config.json")
    assert row["artifact_verification"]["config.json"] is True
    assert "official batch completion requires" in row["classification"]
    assert row["replay_command"] is None
    assert hashes(tmp_path) == before


@pytest.mark.parametrize("damage", ["tamper", "missing_manifest", "uncovered_result", "malformed_json"])
def test_inspection_never_labels_invalid_artifacts_verified(tmp_path, damage):
    path = recorded_fixture(tmp_path, "lab002", 2000)
    if damage == "tamper":
        (path / "result.json").write_text('{"success":false}')
    elif damage == "missing_manifest":
        (path / "manifest.json").unlink()
    elif damage == "malformed_json":
        (path / "result.json").write_text("[")
    else:
        manifest = json.loads((path / "manifest.json").read_text())
        del manifest["files"]["result.json"]
        (path / "manifest.json").write_text(json.dumps(manifest))
    before = hashes(tmp_path)
    row = inspect_run(tmp_path, path.name)
    assert not row["verification"]["valid"]
    assert row["physics"] is None
    assert hashes(tmp_path) == before


@pytest.mark.parametrize("key", ["../outside", "/etc", ".hidden", "a/../b", "..\\outside"])
def test_detail_and_comparison_reject_escaping_run_keys(tmp_path, key):
    with TestClient(create_app(FakeService(tmp_path))) as client:
        assert client.get("/api/run", params={"run_key": key}).status_code == 404
        assert client.post("/api/compare", json={"run_keys": [key, "other"]}).status_code == 409


def test_required_artifact_symlink_cannot_expose_outside_json(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    outside = tmp_path / "private.json"
    outside.write_text('{"private":"OUTSIDE_SENTINEL"}')
    run = root / "trial"
    run.mkdir()
    try:
        (run / "result.json").symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows symlink privilege unavailable without Developer Mode or admin")
        raise
    row = inspect_run(root, "trial")
    assert not row["verification"]["valid"]
    assert "OUTSIDE_SENTINEL" not in json.dumps(row)
    (root / "outside").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        inspect_run(root, "outside")


@pytest.mark.parametrize("mode", ["benchmark", "assistant", "engineering"])
def test_comparison_reuses_mode_gates_and_is_read_only(tmp_path, mode):
    paths = [recorded_fixture(tmp_path, "lab002", seed, mode=mode) for seed in (2000, 2001)]
    before = hashes(tmp_path)
    result = compare_runs(tmp_path, [p.name for p in paths])
    assert result["pooling_allowed"]
    assert result["summary"]["successes"] == 2
    assert result["summary"]["physics_configuration_verified"]
    assert hashes(tmp_path) == before


@pytest.mark.parametrize("mode", ["benchmark", "assistant", "engineering"])
@pytest.mark.parametrize("field", ["friction", "dimensions", "controller", "scorer"])
def test_changed_physical_snapshot_under_unchanged_revision_refuses_pooling(tmp_path, mode, field):
    def alter(record):
        config = deepcopy(record["physics_fingerprint"]["configuration"])
        config["world"][field] = "different recorded physical configuration"
        record.update(fingerprint_fields(make_physics_fingerprint(config)))
    paths = [recorded_fixture(tmp_path, "lab002", 2000, mode=mode),
             recorded_fixture(tmp_path, "lab002", 2001, mode=mode, change=alter)]
    before = hashes(tmp_path)
    result = compare_runs(tmp_path, [p.name for p in paths])
    assert not result["pooling_allowed"]
    assert result["summary"]["successes"] is None
    assert "incompatible physics" in " ".join(result["validation_issues"])
    assert len(result["runs"]) == 2
    assert hashes(tmp_path) == before


def test_reporting_only_source_change_is_compatible(tmp_path):
    paths = [recorded_fixture(tmp_path, "lab002", 2000), recorded_fixture(
        tmp_path, "lab002", 2001, change=lambda r: r["provenance"].update(source_sha256="c" * 64))]
    assert compare_runs(tmp_path, [p.name for p in paths])["pooling_allowed"]


@pytest.mark.parametrize("mode", ["benchmark", "assistant", "engineering"])
def test_different_viewer_configurations_refuse_pooling(tmp_path, mode):
    paths = [recorded_fixture(tmp_path, "lab002", 2000, mode=mode, change=lambda r: r.update(viewer=False)),
             recorded_fixture(tmp_path, "lab002", 2001, mode=mode, change=lambda r: r.update(viewer=True))]
    result = compare_runs(tmp_path, [p.name for p in paths])
    assert not result["pooling_allowed"]
    assert result["summary"]["successes"] is None


def test_different_external_operator_labels_refuse_pooling(tmp_path):
    paths = [recorded_fixture(tmp_path, "lab002", 2000, mode="assistant"),
             recorded_fixture(tmp_path, "lab002", 2001, mode="assistant",
                              change=lambda r: r.update(external_operator_model="another-operator"))]
    result = compare_runs(tmp_path, [p.name for p in paths])
    assert not result["pooling_allowed"]
    assert result["summary"]["successes"] is None


def test_duplicate_official_seed_cannot_complete_fixed_seed_batch(tmp_path):
    paths = [recorded_fixture(tmp_path, "lab002", seed) for seed in (2000, 2000, 2001)]
    result = compare_runs(tmp_path, [p.name for p in paths])
    summary = result["summary"]
    assert not summary["complete_fixed_seed_set"]
    assert not summary["official_batch_complete"]
    assert summary["success_rate_all_seeds"] is None
    assert summary["acceptance"] == "blocked_or_not_verified"


def test_duplicate_external_seed_refuses_pooling(tmp_path):
    paths = [recorded_fixture(tmp_path, "lab002", 2000, mode="assistant") for _ in range(2)]
    result = compare_runs(tmp_path, [p.name for p in paths])
    assert not result["pooling_allowed"]
    assert result["summary"]["duplicate_seeds"] == [2000]
    assert result["summary"]["successes"] is None


@pytest.mark.parametrize("status", ["cancelled", "safety_abort", "technical_abort"])
def test_unscored_outcomes_are_not_counted_as_task_failures(tmp_path, status):
    def unscored(record):
        record.update(status=status, success=None)
        record["privileged_evaluation"]["success"] = None
    paths = [recorded_fixture(tmp_path, "lab002", 2000),
             recorded_fixture(tmp_path, "lab002", 2001, change=unscored)]
    result = compare_runs(tmp_path, [p.name for p in paths])
    assert result["summary"]["scored_trials"] == 1
    assert result["summary"]["success_rate_scored"] == 1
    assert result["summary"]["success_rate_all_seeds"] is None
    assert result["runs"][1]["outcome_type"] == "unscored_" + status


def test_mixed_modes_and_invalid_records_keep_columns_without_pooling(tmp_path):
    paths = [recorded_fixture(tmp_path, "lab002", 2000),
             recorded_fixture(tmp_path, "lab002", 2001, mode="assistant")]
    result = compare_runs(tmp_path, [p.name for p in paths])
    assert not result["pooling_allowed"]
    assert result["summary"] is None
    assert len(result["runs"]) == 2
    (paths[1] / "manifest.json").unlink()
    assert "verification" in " ".join(compare_runs(tmp_path, [p.name for p in paths])["validation_issues"])


@pytest.mark.parametrize("mode", ["assistant", "engineering"])
@pytest.mark.parametrize("fault", ["status_conflict", "evaluator_conflict", "evaluator_missing",
                                 "missing_scored_success", "unscored_true", "unscored_false"])
def test_manifest_valid_contradictory_outcomes_cannot_contribute_successes(tmp_path, mode, fault):
    def contradict(record):
        if fault == "status_conflict":
            record["status"] = "task_failure"
        elif fault == "evaluator_conflict":
            record["privileged_evaluation"]["success"] = False
        elif fault == "evaluator_missing":
            record["privileged_evaluation"].pop("success")
        elif fault == "missing_scored_success":
            record["success"] = None
        else:
            record.update(status="cancelled", success=fault == "unscored_true")

    paths = [recorded_fixture(tmp_path, "lab002", 2000, mode=mode),
             recorded_fixture(tmp_path, "lab002", 2001, mode=mode, change=contradict)]
    before = hashes(tmp_path)
    result = compare_runs(tmp_path, [path.name for path in paths])
    assert all(row["verification"]["valid"] for row in result["runs"])
    assert not result["pooling_allowed"]
    assert result["summary"]["successes"] is None
    assert any("evaluator result" in issue or "Unscored outcomes" in issue
               for issue in result["validation_issues"])
    assert hashes(tmp_path) == before


@pytest.mark.parametrize("mode", ["assistant", "engineering"])
@pytest.mark.parametrize("status", ["cancelled", "safety_abort", "technical_abort"])
def test_unscored_outcome_may_retain_incomplete_physical_evaluation(tmp_path, mode, status):
    def interrupt(record):
        record.update(status=status, success=None)
        record["privileged_evaluation"]["success"] = False

    paths = [recorded_fixture(tmp_path, "lab002", 2000, mode=mode),
             recorded_fixture(tmp_path, "lab002", 2001, mode=mode, change=interrupt)]
    result = compare_runs(tmp_path, [path.name for path in paths])
    assert result["pooling_allowed"]
    assert result["summary"]["successes"] == 1
    assert result["runs"][1]["outcome_type"] == "unscored_" + status


def test_historical_lab001_is_readable_without_backfilled_fingerprint(tmp_path):
    paths = [recorded_fixture(tmp_path, "lab001", seed, legacy=True) for seed in (1000, 1001)]
    before = hashes(tmp_path)
    detail = inspect_run(tmp_path, paths[0].name)
    assert detail["verification"]["valid"]
    assert detail["physics"]["physics_compatibility_basis"] == "legacy_source"
    assert not detail["physics"]["physics_configuration_verified"]
    assert compare_runs(tmp_path, [p.name for p in paths])["pooling_allowed"]
    assert hashes(tmp_path) == before
    assert "physics_fingerprint" not in json.loads((paths[0] / "result.json").read_text())


def test_http_comparison_bounds_origin_and_native_replay_command(tmp_path):
    paths = [recorded_fixture(tmp_path, "lab002", seed) for seed in (2000, 2001)]
    (paths[0] / "replay.rrd").write_bytes(b"download fixture, not native replay evidence")
    service = FakeService(tmp_path)
    with TestClient(create_app(service)) as client:
        assert client.post("/api/compare", json={"run_keys": [paths[0].name]}).status_code == 422
        assert client.post("/api/compare", json={"run_keys": ["a"] * 5}).status_code == 422
        assert client.post("/api/compare", json={"run_keys": ["a" * 1025, "b"]}).status_code == 422
        assert client.get("/api/run", params={"run_key": "a" * 1025}).status_code == 422
        assert client.post("/api/compare", json={"run_keys": [paths[0].name] * 2}).status_code == 409
        assert client.post("/api/compare", json={"run_keys": [p.name for p in paths]},
                           headers={"Origin": "https://untrusted.example"}).status_code == 403
        assert client.post("/api/compare", json={"run_keys": [p.name for p in paths]}).json()["pooling_allowed"]
        detail = client.get("/api/run", params={"run_key": paths[0].name}).json()
        assert detail["replay_command"].startswith("openocto replay ")
        assert str(paths[0] / "replay.rrd") in detail["replay_command"]
        assert detail["artifact_verification"]["replay.rrd"] is False
        assert client.get(detail["artifacts"]["replay.rrd"]).status_code == 200


def test_unsupported_engineering_mode_is_rejected_before_worker(tmp_path, monkeypatch):
    from openocto.scenarios import get_scenario
    import openocto.ui.app as ui
    no_script = replace(get_scenario("lab002"), engineering_policy_factory=None)
    monkeypatch.setattr(ui, "get_scenario", lambda _: no_script)
    service = DashboardService(Settings(output_dir=tmp_path, scenario_id="lab002"))
    with pytest.raises(ValueError, match="does not support engineering"):
        service.start(StartRequest(mode="engineering", scenario_id="lab002"))
    assert service._worker is None
    assert "engineering" not in no_script.public_dict()["supported_modes"]


def test_artifact_list_labels_unchecked_and_invalid_json(tmp_path):
    path = recorded_fixture(tmp_path, "lab002", 2000)
    service = DashboardService(Settings(output_dir=tmp_path))
    entry = service.artifacts()[0]
    assert entry["verification"] == "unchecked"
    assert entry["run_key"] == path.name
    (path / "result.json").write_text("[")
    entry = service.artifacts()[0]
    assert entry["verification"] == "invalid JSON"
    assert entry["status"] == "artifact_invalid"
