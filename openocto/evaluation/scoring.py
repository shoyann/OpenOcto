"""Independent recorded-state scoring; never imported into model prompts."""
from __future__ import annotations

from inspect_robots import Score


class LabScorer:
    name = "lab001_sorting"

    def __init__(self, mode: str):
        self.mode = mode

    def __call__(self, record, target):
        if self.mode == "sandbox":
            return Score(None, "Exploratory instruction: no independently defined task predicate")
        if record.status != "success":
            return Score(None, "Technical or interrupted trial: no benchmark verdict")
        truth = record.metadata.get("privileged_evaluation", {})
        success = bool(truth.get("success"))
        return Score(success, "Two matching trays, upright supported vials, 0.5s physical stability and real robot actions required", metadata={"engineering_only": self.mode == "engineering", "external_assistant": self.mode == "assistant", "official_api_benchmark": self.mode == "benchmark", "stable": truth.get("stable"), "real_actions": truth.get("real_actions")})


def classify_outcome(record, mode: str) -> tuple[str, bool | None, str]:
    if record is None:
        return "technical_abort", None, "trial_not_started"
    reason = record.termination_reason or "unspecified"
    if record.status == "cancelled":
        return "cancelled", None, "operator_cancelled"
    if record.status == "error":
        if record.error and "SafetyAbort" in record.error:
            return "safety_abort", None, record.error
        return "technical_abort", None, record.error or "infrastructure_error"
    success = bool(record.metadata.get("privileged_evaluation", {}).get("success"))
    if mode == "sandbox":
        return ("budget_exhausted" if reason == "max_steps" else "exploratory_complete"), None, reason
    if success:
        return "success", True, reason
    if reason == "max_steps":
        return "budget_exhausted", False, "physics_control_step_budget_exhausted"
    return "task_failure", False, reason
