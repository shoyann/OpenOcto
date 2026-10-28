"""Public policy contracts, shared by API, external and simulator adapters."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import re
from typing import Any

import numpy as np
from inspect_robots import Observation
from inspect_robots.errors import PolicyError


class TechnicalAbort(PolicyError):
    """An infrastructure/no-progress guard, never a benchmark task failure."""


@dataclass(frozen=True)
class Capability:
    name: str
    operation: str
    description: str
    requires_target: bool = False
    manipulation: bool = False
    terminal: bool = False

    def __post_init__(self):
        if not all(re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value) for value in (self.name, self.operation)):
            raise ValueError("Capability names and operations must be simple identifiers")
        if not self.description:
            raise ValueError("Capability needs a public description")

    def public_dict(self) -> dict:
        return asdict(self)


def resolve_capability(capabilities, name: str) -> Capability:
    for capability in capabilities:
        if name in (capability.name, capability.operation):
            return capability
    raise ValueError("Unsupported operation for the selected scenario")


def redact(value: Any) -> Any:
    """Remove known credentials and common credential forms from audit text."""
    if isinstance(value, str):
        key = os.environ.get("OPENAI_API_KEY", "")
        if key:
            value = value.replace(key, "[REDACTED]")
        value = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[REDACTED]", value)
        return re.sub(r"(?i)Bearer\s+[A-Za-z0-9._~+/-]+=*", "Bearer [REDACTED]", value)
    if isinstance(value, dict):
        return {str(k): ("[REDACTED]" if str(k).lower() in {"authorization", "api_key", "openai_api_key"} else redact(v)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


PUBLIC_STATE = ("joint_pos", "eef_pos", "gripper")
PUBLIC_FEEDBACK = frozenset({"code", "grasp_detected", "aperture", "position_error", "operation", "message"})


def public_observation(observation: Observation) -> dict[str, Any]:
    status = {key: np.asarray(observation.state[key]).tolist() for key in PUBLIC_STATE if key in observation.state}
    raw = observation.extra.get("feedback", {})
    feedback = {key: raw[key] for key in PUBLIC_FEEDBACK if isinstance(raw, dict) and key in raw}
    return {"robot": status, "feedback": feedback, "control_steps": int(observation.extra.get("env_step", observation.extra.get("control_steps", 0)))}


def validate_plan(controls, action_space) -> np.ndarray:
    controls = np.asarray(controls, dtype=np.float64)
    if controls.ndim != 2 or tuple(controls.shape[1:]) != tuple(action_space.shape) or len(controls) < 1 or not np.isfinite(controls).all():
        raise TechnicalAbort("invalid_controller_plan")
    return controls
