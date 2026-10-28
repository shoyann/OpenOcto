"""Read recorded protocol snapshots without consulting today's scenario registry."""
from __future__ import annotations

import json
import math
from typing import Any


LEGACY_INSTRUCTION = "Identify the red and blue sample vials and place each into the tray matching its color."
LEGACY_SEEDS = tuple(range(1000, 1010))


def _legacy_protocol(record: dict[str, Any]) -> dict[str, Any]:
    # Compatibility interpretation for the released V0.1 record format only.
    # No legacy file is modified, and these records cannot pool with V0.2.
    return {
        "protocol_revision": "openocto-lab001-legacy-v0.1", "scenario_id": "lab001",
        "scenario_revision": record.get("scene_revision") or "lab001-v0.1",
        "scoring_version": "lab001-stability-v2", "seeds": list(LEGACY_SEEDS),
        "instruction": LEGACY_INSTRUCTION,
        "control_step_budget": record.get("control_step_budget"),
        "physics_timestep_seconds": record.get("physics_timestep_seconds", record.get("physics_dt")),
    }


def recorded_protocol(record: dict[str, Any]) -> dict[str, Any]:
    """Validate an immutable protocol snapshot, or identify a legacy V0.1 row."""
    identity_keys = ("scenario_id", "scenario_revision", "benchmark_protocol")
    if not any(key in record for key in identity_keys):
        return _legacy_protocol(record)
    protocol = record.get("benchmark_protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Scenario-aware records require a benchmark_protocol snapshot")
    required = ("protocol_revision", "scenario_id", "scenario_revision", "scoring_version", "instruction")
    if any(not isinstance(protocol.get(key), str) or not protocol[key].strip() for key in required):
        raise ValueError("Recorded scenario protocol has missing identity or task fields")
    if protocol["protocol_revision"] != "openocto-scenario-v1":
        raise ValueError("Unsupported recorded scenario protocol revision")
    seeds = protocol.get("seeds")
    if (not isinstance(seeds, list) or not seeds
            or any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Recorded scenario protocol requires a nonempty unique integer seed set")
    budget, timestep = protocol.get("control_step_budget"), protocol.get("physics_timestep_seconds")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0:
        raise ValueError("Recorded scenario protocol requires a positive physical-step budget")
    if (not isinstance(timestep, (int, float)) or isinstance(timestep, bool)
            or not math.isfinite(timestep) or timestep <= 0):
        raise ValueError("Recorded scenario protocol requires a positive physical timestep")
    for key in ("scenario_id", "scenario_revision", "scoring_version", "control_step_budget"):
        if record.get(key) != protocol[key]:
            raise ValueError(f"Recorded {key} disagrees with the scenario protocol")
    for key in ("instruction", "task_instruction"):
        if record.get(key) is not None and record[key] != protocol["instruction"]:
            raise ValueError("Recorded instruction disagrees with the fixed scenario protocol")
    for key in ("physics_dt", "physics_timestep_seconds"):
        if record.get(key) is not None and record[key] != timestep:
            raise ValueError("Recorded physical timestep disagrees with the scenario protocol")
    evaluation = record.get("privileged_evaluation")
    if isinstance(evaluation, dict) and evaluation.get("scoring_version") != protocol["scoring_version"]:
        raise ValueError("Independent scoring version disagrees with the scenario protocol")
    return dict(protocol)


def batch_protocol(records: list[dict[str, Any]], expected_protocol: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[str], bool]:
    """Return reporting context plus issues; any issue prohibits pooled scores."""
    declared = None
    if expected_protocol is not None:
        declared = recorded_protocol({**expected_protocol, "benchmark_protocol": expected_protocol})
    protocols, issues = [], []
    for record in records:
        try:
            protocols.append(recorded_protocol(record))
        except ValueError as exc:
            issues.append(str(exc))
    signatures = {json.dumps(protocol, sort_keys=True) for protocol in protocols}
    if len(signatures) > 1:
        issues.append("Scenario, protocol, seed set or budgets differ; legacy and scenario-aware records cannot be pooled")
    if declared is not None and any(protocol != declared for protocol in protocols):
        issues.append("Recorded scenario protocol differs from the requested batch protocol")
    protocol = declared or (protocols[0] if protocols else _legacy_protocol({}))
    homogeneous = bool(records) and len(protocols) == len(records) and len(signatures) == 1 and not issues
    return protocol, list(dict.fromkeys(issues)), homogeneous
