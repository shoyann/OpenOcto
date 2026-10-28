"""Independent recorded-state scoring; never imported into model prompts."""
from __future__ import annotations

from inspect_robots import Score


class ScenarioScorer:

    def __init__(self, mode: str, *, description: str, name: str, scoring_version: str):
        self.mode = mode
        self.description, self.name, self.scoring_version = description, name, scoring_version

    def __call__(self, record, target):
        if self.mode == "sandbox":
            return Score(None, "Exploratory instruction: no independently defined task predicate")
        if record.status != "success":
            return Score(None, "Technical or interrupted trial: no benchmark verdict")
        truth = record.metadata.get("privileged_evaluation", {})
        success = bool(truth.get("success"))
        return Score(success, self.description, metadata={"scoring_version": self.scoring_version, "engineering_only": self.mode == "engineering", "external_assistant": self.mode == "assistant", "official_api_benchmark": self.mode == "benchmark", "stable": truth.get("stable"), "real_actions": truth.get("real_actions")})


class LabScorer(ScenarioScorer):
    """V0.1 import compatibility; the runner always uses a scenario-owned scorer."""
    def __init__(self, mode):
        from openocto.scenarios import get_scenario
        spec = get_scenario()
        super().__init__(mode, description=spec.score_description, name=spec.id,
                         scoring_version=spec.scoring_version)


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
