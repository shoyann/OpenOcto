"""Semantic checks of recorded outcomes, separate from artifact integrity.

These checks compare recorded claims. They neither rerun the physical evaluator
nor change historical evidence, and callers must establish artifact integrity
before presenting a checked outcome as verified.
"""
from __future__ import annotations

from typing import Any


SCORABLE_STATUSES = frozenset({"success", "task_failure", "budget_exhausted"})
UNSCORED_STATUSES = frozenset({"blocked", "cancelled", "interrupted", "safety_abort", "technical_abort"})


def validate_outcome(record: dict[str, Any]) -> dict[str, Any]:
    """Return a task verdict only when all recorded scored claims agree."""
    status, success = record.get("status"), record.get("success")
    issues = []
    exploratory = (record.get("mode") == "sandbox" and isinstance(status, str)
                   and status in {"exploratory_complete", "budget_exhausted"})
    scored = isinstance(status, str) and status in SCORABLE_STATUSES and not exploratory
    if scored:
        truth = record.get("privileged_evaluation")
        expected = status == "success"
        if record.get("mode") == "sandbox":
            issues.append("Exploratory runs have no independently defined task verdict")
        elif (success is not expected or not isinstance(truth, dict)
                or truth.get("success") is not expected):
            issues.append("Scored status disagrees with the independent evaluator result; "
                          "status, success and evaluator success must agree as booleans")
    elif exploratory or (isinstance(status, str) and status in UNSCORED_STATUSES):
        if success is not None:
            issues.append("Unscored outcomes must not claim a task success or failure")
        # An interrupted run may retain an unfinished physical evaluation. It
        # is diagnostic evidence, never an independently scored task verdict.
    else:
        issues.append("Missing or unsupported outcome status; no task verdict can be verified")
    valid = not issues
    return {"valid": valid, "scored": scored and valid,
            "success": success if scored and valid else None, "issues": issues}
