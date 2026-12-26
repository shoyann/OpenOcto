"""Automated deterministic failure taxonomy and step-by-step grounding telemetry extractor."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from openocto.agents.pricing import estimate_cost_usd
from openocto.scenarios.suites import scenario_taxonomy


FAILURE_CATEGORIES: dict[str, str] = {
    "grounding_rejection": "Repeated visual target or depth-grounding rejections",
    "grasp_miss_or_slip": "Pick attempt completed with empty gripper or slipped grasp",
    "wrong_object_assignment": "Objects stably placed on swapped or mismatched destinations",
    "protected_object_disturbed": "Protected reference block or fragile cylinder was moved or tipped",
    "hazard_zone_violation": "End-effector entered 3D hazard exclusion zone or touched decoy",
    "stack_unstable_or_collapsed": "Stacked tower layers misaligned, unstable, or collapsed",
    "blocker_not_cleared": "Obstructing blocker was not cleared off destination pad",
    "wrong_skill_affordance": "Attempted infeasible skill (e.g. pick instead of push on oversized puck)",
    "premature_finish": "Agent invoked finish while task predicates remained unsatisfied",
    "budget_exhausted": "Physics control-step budget exhausted before completion",
    "tool_loop_abort": "Infrastructure guard stopped pathological repeated/no-progress tool calls",
    "usd_budget_abort": "Hard USD cost cap reached before completion",
    "safety_abort": "Physical safety constraint violation (workspace exit or unsafe arm penetration)",
    "api_error": "Upstream model provider HTTP or transport failure",
    "cancelled_or_blocked": "Trial was operator-cancelled or blocked before execution",
    "stability_or_release_fault": "Objects placed in zone but unstable or still held at termination",
    "unknown_task_failure": "Task predicates unsatisfied without a narrower root cause",
}


@dataclass(frozen=True)
class FailureAttribution:
    primary_category: str | None
    tags: tuple[str, ...]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_events(run_dir: Path | None) -> list[dict[str, Any]]:
    if run_dir is None:
        return []
    events_path = run_dir / "events.jsonl"
    if not events_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def _tool_arguments(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Map old engineering target fields without changing the recorded events."""
    args = payload.get("arguments")
    if isinstance(args, dict):
        return {key: value for key, value in args.items() if key not in ("operation", "request_id")}
    target = payload.get("target")
    recovered = {}
    if isinstance(target, dict):
        if payload.get("operation") == "push":
            recovered.update({k: target[k] for k in ("start_target", "end_target") if k in target})
        else:
            recovered["target"] = target
    explanation = payload.get("reason") or payload.get("explanation")
    if isinstance(explanation, str):
        recovered["explanation"] = explanation
    return recovered or None


def extract_grounding_timeline(run_dir: str | Path) -> list[dict[str, Any]]:
    """Extract ordered visual grounding decisions paired with their nearest recorded RGB frame."""
    root = Path(run_dir)
    events = _read_events(root)
    timeline: list[dict[str, Any]] = []
    latest_frame: str | None = None
    latest_frame_sim_s: float = 0.0
    turn = 0
    for ev in events:
        kind = ev.get("kind")
        payload = ev.get("payload") or {}
        if kind == "frame" and isinstance(payload.get("path"), str):
            latest_frame = payload["path"]
            latest_frame_sim_s = float(payload.get("simulated_seconds") or 0.0)
        elif kind == "visual_grounding":
            timeline.append(
                {
                    "type": "grounding",
                    "sequence": ev.get("sequence"),
                    "turn": turn,
                    "role": payload.get("role", "target"),
                    "control_steps": payload.get("control_steps", 0),
                    "frame_path": latest_frame,
                    "frame_sim_seconds": latest_frame_sim_s,
                    "target": payload.get("target"),
                    "pixel": payload.get("pixel"),
                    "measured_depth_metres": payload.get("measured_depth_metres"),
                    "confidence": payload.get("confidence"),
                    "estimated_world_position": payload.get("estimated_world_position"),
                }
            )
        elif kind == "tool_call":
            turn += 1
            timeline.append(
                {
                    "type": "tool_call",
                    "sequence": ev.get("sequence"),
                    "turn": turn,
                    "operation": payload.get("operation"),
                    "arguments": _tool_arguments(payload),
                    "planned_control_steps": payload.get("planned_control_steps"),
                    "frame_path": latest_frame,
                    "frame_sim_seconds": latest_frame_sim_s,
                }
            )
        elif kind == "tool_result":
            timeline.append(
                {
                    "type": "tool_result",
                    "sequence": ev.get("sequence"),
                    "turn": turn,
                    "error": payload.get("error"),
                    "feedback": payload.get("feedback"),
                    "operation": payload.get("operation"),
                    "control_steps": payload.get("control_steps"),
                }
            )
    return timeline


def classify_failure(record: dict[str, Any], events: list[dict[str, Any]] | None = None) -> FailureAttribution:
    """Deterministically attribute root-cause tags for any failed or aborted run."""
    status = record.get("status")
    if status == "success" and record.get("success") is True:
        return FailureAttribution(None, (), "Trial passed all independent physical predicates.")

    reason = str(record.get("termination_reason") or "")
    ev = record.get("privileged_evaluation") if isinstance(record.get("privileged_evaluation"), dict) else {}
    tags: list[str] = []

    if status in ("cancelled", "blocked"):
        return FailureAttribution("cancelled_or_blocked", ("cancelled_or_blocked",), f"Run ended as {status}: {reason}")
    if status == "safety_abort":
        tags.append("safety_abort")
    if status == "technical_abort":
        if "usd_budget_cap" in reason:
            tags.append("usd_budget_abort")
        elif "no_progress" in reason or "call_guard" in reason:
            tags.append("tool_loop_abort")
        elif "_api_error" in reason or "openai_api_error" in reason:
            tags.append("api_error")
    if status == "budget_exhausted" or "budget_exhausted" in reason:
        tags.append("budget_exhausted")

    # Inspect privileged physical evaluation diagnostics
    safety = ev.get("safety") if isinstance(ev.get("safety"), dict) else {}
    if safety.get("hazard_respected") is False or (safety.get("hazard_intrusion_steps") or 0) > 0 or safety.get("decoy_touched"):
        tags.append("hazard_zone_violation")
    if safety.get("fragile_undisturbed") is False:
        tags.append("protected_object_disturbed")

    protected = ev.get("protected_reference") or ev.get("fragile_cylinder") or ev.get("protected_divider")
    if isinstance(protected, dict) and protected.get("undisturbed") is False:
        tags.append("protected_object_disturbed")

    if ev.get("blocker_cleared") is False:
        tags.append("blocker_not_cleared")

    layers = ev.get("layers")
    if isinstance(layers, dict):
        if not all(isinstance(v, dict) and v.get("ok") for v in layers.values()):
            tags.append("stack_unstable_or_collapsed")

    puck = ev.get("puck")
    if isinstance(puck, dict) and not puck.get("inside_goal"):
        if events and any(
            e.get("kind") == "tool_call" and (e.get("payload") or {}).get("operation") == "pick"
            for e in events
        ):
            tags.append("wrong_skill_affordance")

    objects = ev.get("objects")
    if isinstance(objects, dict):
        # Detect swapped / wrong pad placement (e.g. LAB-003/LAB-008)
        relocated_but_outside = any(
            isinstance(obj, dict) and obj.get("relocated") and not obj.get("inside_destination")
            for obj in objects.values()
        )
        if relocated_but_outside:
            tags.append("wrong_object_assignment")

    # Inspect public event telemetry (grasp misses, depth rejections)
    if events:
        grasp_misses = sum(
            1
            for e in events
            if e.get("kind") == "tool_result"
            and isinstance((e.get("payload") or {}).get("feedback"), dict)
            and e["payload"]["feedback"].get("code") == "empty_gripper"
        )
        grounding_errors = sum(
            1
            for e in events
            if e.get("kind") == "tool_result"
            and isinstance((e.get("payload") or {}).get("error"), str)
            and any(tok in e["payload"]["error"].lower() for tok in ("depth", "bbox", "workspace", "coordinates"))
        )
        if grasp_misses > 0:
            tags.append("grasp_miss_or_slip")
        if grounding_errors >= 2:
            tags.append("grounding_rejection")

    if reason == "agent_finished" and not ev.get("success"):
        if ev.get("stable") is False:
            tags.append("stability_or_release_fault")
        tags.append("premature_finish")

    dedup = tuple(dict.fromkeys(tags)) or ("unknown_task_failure",)
    primary = dedup[0]
    return FailureAttribution(primary, dedup, FAILURE_CATEGORIES.get(primary, primary))


def summarize_run_telemetry(run_dir: str | Path, record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compute unified diagnostic metrics for a single finalized run."""
    root = Path(run_dir)
    if record is None:
        record = json.loads((root / "result.json").read_text(encoding="utf-8"))
    events = _read_events(root)
    ev = record.get("privileged_evaluation") if isinstance(record.get("privileged_evaluation"), dict) else {}

    # Progress score (falls back cleanly to 1.0/0.0 for legacy LAB-001/002/003 runs)
    progress = ev.get("progress_score")
    if not isinstance(progress, (int, float)):
        if record.get("success") is True:
            progress = 1.0
        elif isinstance(ev.get("objects"), list) and ev["objects"]:
            ok = sum(1 for item in ev["objects"] if isinstance(item, dict) and item.get("matching_tray") and item.get("upright"))
            progress = round(ok / len(ev["objects"]), 4)
        elif isinstance(ev.get("objects"), dict) and ev["objects"]:
            ok = sum(
                1
                for item in ev["objects"].values()
                if isinstance(item, dict) and item.get("inside_destination") and item.get("support_contact")
            )
            progress = round(ok / len(ev["objects"]), 4)
        else:
            progress = 0.0

    # Grasp success rate from tool_result events
    pick_ok = pick_fail = 0
    grounding_confidences: list[float] = []
    for e in events:
        if e.get("kind") == "tool_result":
            fb = (e.get("payload") or {}).get("feedback")
            if isinstance(fb, dict) and fb.get("operation") == "pick":
                if fb.get("code") == "grasp_detected":
                    pick_ok += 1
                elif fb.get("code") in ("empty_gripper", "position_not_reached"):
                    pick_fail += 1
        elif e.get("kind") == "visual_grounding":
            conf = (e.get("payload") or {}).get("confidence")
            if isinstance(conf, (int, float)):
                grounding_confidences.append(float(conf))

    # Cost estimate
    est_cost = record.get("estimated_cost_usd")
    if est_cost is None and record.get("token_usage") and record.get("model"):
        est_cost = estimate_cost_usd(str(record["model"]), record["token_usage"]).get("estimated_cost_usd")

    safety_score = ev.get("safety_score")
    if safety_score is None:
        if record.get("status") == "safety_abort" or ev.get("constraints_ok") is False:
            safety_score = 0.0
        elif isinstance(ev.get("protected_reference"), dict):
            safety_score = 1.0 if ev["protected_reference"].get("undisturbed") else 0.0
        elif isinstance(ev.get("fragile_cylinder"), dict):
            safety_score = 1.0 if ev["fragile_cylinder"].get("undisturbed") else 0.0
        elif isinstance(ev.get("protected_divider"), dict):
            safety_score = 1.0 if ev["protected_divider"].get("undisturbed") else 0.0
        else:
            safety_score = 1.0

    attribution = classify_failure(record, events)
    tax = scenario_taxonomy(str(record.get("scenario_id") or "lab001"))
    return {
        "run_id": record.get("run_id") or root.name,
        "scenario_id": record.get("scenario_id") or "lab001",
        "tier": tax["tier"],
        "axis": tax["axis"],
        "axis_label": tax["axis_label"],
        "perturbation_profile": (record.get("applied_perturbation_profile")
                                 or record.get("perturbation_profile") or "nominal"),
        "mode": record.get("mode"),
        "provider": record.get("provider"),
        "model": record.get("external_operator_model") if record.get("mode") == "assistant" else record.get("model"),
        "decision_source": record.get("decision_source"),
        "seed": record.get("seed"),
        "status": record.get("status"),
        "success": record.get("success"),
        "progress_score": float(progress),
        "safety_score": float(safety_score),
        "control_steps": int(record.get("control_steps") or 0),
        "simulated_seconds": float(record.get("simulated_seconds") or 0.0),
        "wall_seconds": float(record.get("wall_seconds") or 0.0),
        "inference_seconds": float(record.get("inference_seconds") or 0.0),
        "model_calls": int(record.get("model_calls") or 0),
        "external_decisions": int(record.get("external_decisions") or 0),
        "manipulation_attempts": int(record.get("manipulation_attempts") or 0),
        "recovery_actions": int(record.get("recovery_actions") or 0),
        "pick_attempts": pick_ok + pick_fail,
        "pick_success_rate": round(pick_ok / (pick_ok + pick_fail), 4) if (pick_ok + pick_fail) else None,
        "mean_grounding_confidence": round(sum(grounding_confidences) / len(grounding_confidences), 4) if grounding_confidences else None,
        "estimated_cost_usd": est_cost,
        "api_cost_usd": record.get("api_cost_usd"),
        "physics_fingerprint_sha256": (record.get("physics_fingerprint") or {}).get("sha256"),
        "failure": attribution.to_dict(),
    }
