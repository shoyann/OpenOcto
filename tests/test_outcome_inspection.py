"""Artifact hashes cannot establish that a recorded task verdict is consistent."""
import json

from fastapi.testclient import TestClient
import pytest

from openocto.reporting.inspection import inspect_run
from openocto.ui.app import create_app
from test_scenario_reporting import recorded_fixture
from test_ui import FakeService
from test_workbench import hashes


@pytest.fixture(params=["inspection", "http_details"])
def details(request, tmp_path):
    if request.param == "inspection":
        yield lambda path: inspect_run(tmp_path, path.name)
    else:
        with TestClient(create_app(FakeService(tmp_path))) as client:
            def fetch(path):
                response = client.get("/api/run", params={"run_key": path.name})
                assert response.status_code == 200
                return response.json()
            yield fetch


@pytest.mark.parametrize("status,success", [
    ("success", True), ("task_failure", False), ("budget_exhausted", False),
])
def test_scored_outcome_requires_consistent_independent_evaluation(tmp_path, details, status, success):
    def outcome(record):
        record.update(status=status, success=success)
        record["privileged_evaluation"]["success"] = success

    path = recorded_fixture(tmp_path, "lab002", 2000, change=outcome)
    before = hashes(tmp_path)
    row = details(path)
    assert row["verification"]["valid"] is True
    assert row["outcome_verification"] == {
        "checked": True, "valid": True, "scored": True, "success": success, "issues": [],
    }
    assert row["outcome_type"] == "scored_task_outcome"
    assert hashes(tmp_path) == before


@pytest.mark.parametrize("status,success,evaluator", [
    pytest.param("success", True, False, id="success-evaluator-failure"),
    pytest.param("success", False, False, id="success-status-contradicts-failure"),
    pytest.param("success", False, True, id="success-top-level-false"),
    pytest.param("task_failure", True, True, id="failure-status-contradicts-success"),
    pytest.param("task_failure", False, True, id="failure-evaluator-success"),
    pytest.param("budget_exhausted", False, True, id="budget-evaluator-success"),
    pytest.param("budget_exhausted", True, True, id="budget-claims-success"),
    pytest.param("success", None, True, id="scored-null-verdict"),
    pytest.param("success", 1, True, id="integer-top-level-verdict"),
    pytest.param("task_failure", 0, False, id="zero-top-level-verdict"),
    pytest.param("success", "true", True, id="string-top-level-verdict"),
    pytest.param("success", True, 1, id="integer-evaluator-verdict"),
    pytest.param("task_failure", False, 0, id="zero-evaluator-verdict"),
    pytest.param("success", True, "true", id="string-evaluator-verdict"),
    pytest.param("success", True, None, id="null-evaluator-verdict"),
    pytest.param("cancelled", True, True, id="cancelled-claims-success"),
    pytest.param("technical_abort", False, False, id="technical-claims-task-failure"),
    pytest.param("blocked", True, True, id="blocked-claims-success"),
    pytest.param("safety_abort", False, False, id="safety-claims-task-failure"),
])
def test_artifact_valid_contradictions_are_never_verified_task_verdicts(
        tmp_path, details, status, success, evaluator):
    def outcome(record):
        record.update(status=status, success=success)
        record["privileged_evaluation"]["success"] = evaluator

    path = recorded_fixture(tmp_path, "lab002", 2000, change=outcome)
    original = json.loads((path / "result.json").read_text())
    before = hashes(tmp_path)
    row = details(path)
    assert row["verification"]["valid"] is True
    assert row["artifact_verification"]["result.json"] is True
    assert row["outcome_verification"]["checked"] is True
    assert row["outcome_verification"]["valid"] is False
    assert row["outcome_verification"]["scored"] is False
    assert row["outcome_verification"]["success"] is None
    assert row["outcome_verification"]["issues"]
    assert row["outcome_type"] == "unverified_outcome"
    assert row["result"] == original
    assert hashes(tmp_path) == before


@pytest.mark.parametrize("fault", [
    "missing_evaluation", "missing_evaluator_success", "null_evaluation", "list_evaluation",
    "missing_status", "unknown_status", "list_status", "missing_success",
])
def test_incomplete_or_malformed_outcome_is_readable_but_not_verified(tmp_path, details, fault):
    def corrupt(record):
        if fault == "missing_evaluation":
            record.pop("privileged_evaluation")
        elif fault == "missing_evaluator_success":
            record["privileged_evaluation"].pop("success")
        elif fault == "null_evaluation":
            record["privileged_evaluation"] = None
        elif fault == "list_evaluation":
            record["privileged_evaluation"] = []
        elif fault == "missing_status":
            record.pop("status")
        elif fault == "unknown_status":
            record.update(status="historical_unknown", success=None)
        elif fault == "list_status":
            record["status"] = ["success"]
        else:
            record.pop("success")

    path = recorded_fixture(tmp_path, "lab002", 2000, change=corrupt)
    original = json.loads((path / "result.json").read_text())
    before = hashes(tmp_path)
    row = details(path)
    assert row["verification"]["valid"] is True
    assert row["outcome_verification"]["valid"] is False
    assert row["outcome_verification"]["success"] is None
    assert row["outcome_verification"]["issues"]
    assert row["outcome_type"] == "unverified_outcome"
    assert row["result"] == original
    assert hashes(tmp_path) == before


@pytest.mark.parametrize("status,evaluation", [
    ("blocked", None), ("cancelled", {"success": False}),
    ("safety_abort", {"success": True}), ("technical_abort", {"success": None}),
    ("interrupted", {"success": False}),
])
def test_interruption_preserves_diagnostics_without_a_task_verdict(tmp_path, details, status, evaluation):
    def outcome(record):
        record.update(status=status, success=None)
        if evaluation is None:
            record.pop("privileged_evaluation")
        else:
            record["privileged_evaluation"].update(evaluation)

    path = recorded_fixture(tmp_path, "lab002", 2000, change=outcome)
    original = json.loads((path / "result.json").read_text())
    before = hashes(tmp_path)
    row = details(path)
    assert row["verification"]["valid"] is True
    assert row["outcome_verification"] == {
        "checked": True, "valid": True, "scored": False, "success": None, "issues": [],
    }
    assert row["outcome_type"] == "unscored_" + status
    assert row["result"] == original
    assert hashes(tmp_path) == before


@pytest.mark.parametrize("status", ["exploratory_complete", "budget_exhausted"])
def test_sandbox_completion_has_no_independent_task_verdict(tmp_path, details, status):
    def outcome(record):
        record.update(status=status, success=None)
        record["privileged_evaluation"]["success"] = True

    path = recorded_fixture(tmp_path, "lab002", 2000, mode="sandbox", change=outcome)
    before = hashes(tmp_path)
    row = details(path)
    assert row["verification"]["valid"] is True
    assert row["outcome_verification"] == {
        "checked": True, "valid": True, "scored": False, "success": None, "issues": [],
    }
    assert row["outcome_type"] == "unscored_" + status
    assert row["result"]["privileged_evaluation"]["success"] is True
    assert hashes(tmp_path) == before


@pytest.mark.parametrize("status,success", [("success", True), ("task_failure", False)])
def test_sandbox_cannot_claim_a_fixed_task_verdict(tmp_path, details, status, success):
    def outcome(record):
        record.update(status=status, success=success)
        record["privileged_evaluation"]["success"] = success

    path = recorded_fixture(tmp_path, "lab002", 2000, mode="sandbox", change=outcome)
    before = hashes(tmp_path)
    row = details(path)
    assert row["verification"]["valid"] is True
    assert row["outcome_verification"]["valid"] is False
    assert row["outcome_verification"]["success"] is None
    assert row["outcome_type"] == "unverified_outcome"
    assert hashes(tmp_path) == before


def test_artifact_integrity_failure_does_not_expose_a_verified_success(tmp_path, details):
    path = recorded_fixture(tmp_path, "lab002", 2000)
    (path / "config.json").write_text("{}")
    before = hashes(tmp_path)
    row = details(path)
    assert row["result"]["success"] is True
    assert row["verification"]["valid"] is False
    assert row["outcome_verification"]["checked"] is False
    assert row["outcome_verification"]["valid"] is None
    assert row["outcome_verification"]["scored"] is False
    assert row["outcome_verification"]["success"] is None
    assert row["outcome_type"] == "unverified_artifact"
    assert hashes(tmp_path) == before


def test_historical_missing_evaluator_is_not_backfilled_or_reclassified_as_success(tmp_path, details):
    path = recorded_fixture(tmp_path, "lab001", 1000, legacy=True,
                            change=lambda record: record["privileged_evaluation"].pop("success"))
    original = json.loads((path / "result.json").read_text())
    before = hashes(tmp_path)
    row = details(path)
    assert row["verification"]["valid"] is True
    assert row["physics"]["physics_compatibility_basis"] == "legacy_source"
    assert row["result"]["success"] is True
    assert row["outcome_verification"]["valid"] is False
    assert row["outcome_verification"]["success"] is None
    assert row["outcome_type"] == "unverified_outcome"
    assert row["result"] == original
    assert "physics_fingerprint" not in row["result"]
    assert "success" not in row["result"]["privileged_evaluation"]
    assert hashes(tmp_path) == before
