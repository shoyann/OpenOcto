"""Universal HTTP Policy Client for benchmarking real VLA / robotics policies.

Allows external Vision-Language-Action models (pi0, OpenVLA, Octo, GR00T, ACT,
Diffusion Policy, or custom Python servers) to run inside OpenOcto's audited
MuJoCo arena with zero privileged state leakage.

Server HTTP contract:
  POST /reset  -> {"scenario_id", "instruction", "action_space", "control_hz"}
  POST /act    -> {"images": {"rgb": "<base64-png>", ...}, "robot": {...},
                   "feedback": {...}, "instruction": str, "control_steps": int,
                   "remaining_control_steps": int, "capabilities": [...]}
  Response:
    Mode A (continuous low-level action chunk):
      {"mode": "action_chunk", "actions": [[x, y, z, grip], ...], "finish": false}
    Mode B (high-level visual skill):
      {"mode": "visual_skill", "operation": "pick", "target": {"bbox": [...], "point": [...]}, "explanation": "..."}
"""
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np
from inspect_robots import Action, ActionChunk, Observation, PolicyBase, PolicyConfig, PolicyInfo
from inspect_robots.errors import ConfigError

from openocto.agents.contracts import (
    TechnicalAbort,
    public_observation,
    resolve_capability,
    validate_plan,
)
from openocto.agents.providers import (
    encode_rgb_base64, is_loopback_url, provider_api_key, redact_all_secrets, validated_endpoint,
)
from openocto.perception import RGBDFrame, VisualTarget, ground_target


class VLAHttpPolicy(PolicyBase):
    """Benchmark any external HTTP-served VLA or learned visuomotor policy."""

    config = PolicyConfig()

    def __init__(
        self,
        settings: Any,
        *,
        frame: Callable[[], RGBDFrame],
        plan: Callable[..., np.ndarray],
        checkpoint: Callable[[], None] = lambda: None,
        emit: Callable[[str, dict], None] = lambda *_: None,
        capabilities=None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.settings, self.frame, self.plan = settings, frame, plan
        if capabilities is None:
            from openocto.scenarios import get_scenario

            capabilities = get_scenario(settings.scenario_id).capabilities
        self.capabilities = tuple(capabilities)
        self.checkpoint, self.emit = checkpoint, emit
        endpoint = getattr(settings, "api_base_url", None) or settings.model
        self.endpoint = validated_endpoint("vla-http", endpoint)
        self.local = is_loopback_url(self.endpoint)
        if not self.local:
            if not settings.allow_paid_api:
                raise ConfigError("Remote VLA requires explicit API authorization")
            if settings.max_usd_budget is not None:
                raise ConfigError("Cannot enforce an estimated budget for unmetered remote VLA")
        api_key = provider_api_key("vla-http", getattr(settings, "api_key_env", None), endpoint=self.endpoint)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(timeout=settings.api_timeout_seconds, headers=headers, transport=transport)
        self.calls = 0
        self.successful_responses = 0
        self.attempts = 0
        self.recovery_actions = 0
        self.inference_seconds = 0.0
        self.instruction = ""
        self.history: list[dict[str, Any]] = []
        self._delta = 0

    def bind(self, embodiment_info) -> None:
        self.info = PolicyInfo(
            "openocto/vla-http",
            embodiment_info.action_space,
            embodiment_info.observation_space,
            embodiment_info.control_hz,
            self.settings.model,
        )

    def reset(self, scene) -> None:
        self.instruction = redact_all_secrets(scene.instruction)
        self.calls = self.successful_responses = self.attempts = self.recovery_actions = 0
        self.inference_seconds = 0.0
        self.history = []
        self._delta = 0
        try:
            self._client.post(
                f"{self.endpoint}/reset",
                json={
                    "scenario_id": self.settings.scenario_id,
                    "instruction": self.instruction,
                    "control_hz": self.info.control_hz,
                    "action_dim": list(self.info.action_space.shape),
                    "action_low": np.asarray(self.info.action_space.low).tolist(),
                    "action_high": np.asarray(self.info.action_space.high).tolist(),
                },
            )
        except httpx.HTTPError:
            # Stateless VLA servers may only implement /act.
            pass

    def act(self, observation: Observation) -> ActionChunk:
        self.checkpoint()
        if self.calls >= self.settings.max_model_calls:
            raise TechnicalAbort("vla_call_guard: infrastructure limit; no benchmark verdict")
        state = public_observation(observation)
        images = {name: encode_rgb_base64(img) for name, img in observation.images.items() if img is not None}
        payload = {
            **state,
            "instruction": self.instruction,
            "scenario_id": self.settings.scenario_id,
            "control_step_budget": self.settings.control_step_budget,
            "remaining_control_steps": max(0, self.settings.control_step_budget - state["control_steps"]),
            "capabilities": [c.public_dict() for c in self.capabilities],
            "images": images,
        }
        start = time.monotonic()
        self.calls += 1
        try:
            resp = self._client.post(f"{self.endpoint}/act", json=payload)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            raise TechnicalAbort(f"vla_http_error:{type(exc).__name__}") from None
        finally:
            latency = time.monotonic() - start
            self.inference_seconds += latency
        self.successful_responses += 1

        mode = data.get("mode", "action_chunk")
        if mode == "visual_skill":
            capability = resolve_capability(self.capabilities, str(data.get("operation", "")))
            operation = capability.operation
            position: Any = None
            arguments = {"explanation": str(data.get("explanation", ""))[:500]}

            def visual_target(name: str) -> VisualTarget:
                target = VisualTarget.model_validate(data[name])
                arguments[name] = target.model_dump(mode="json")
                return target

            if operation == "push":
                rgbd = self.frame()
                start_pos = ground_target(rgbd, visual_target("start_target")).position
                end_pos = ground_target(rgbd, visual_target("end_target")).position
                controls = validate_plan(self.plan(operation, (start_pos, end_pos)), self.info.action_space)
            else:
                if capability.requires_target:
                    grounded = ground_target(self.frame(), visual_target("target"))
                    if grounded.confidence < 0.5:
                        raise TechnicalAbort("vla_low_depth_confidence")
                    position = grounded.position
                controls = validate_plan(self.plan(operation, position), self.info.action_space)
            if capability.manipulation:
                self.attempts += 1
            note = redact_all_secrets({
                "mode": "visual_skill", "operation": operation, "planned_control_steps": len(controls),
                "explanation": arguments["explanation"], "arguments": arguments,
            })
            self.history.append(note)
            self.emit("tool_call", note)
            actions = [
                Action(
                    row,
                    {
                        "operation": operation,
                        "skill_end": i == len(controls) - 1,
                        "openocto_finish": capability.terminal and i == len(controls) - 1,
                    },
                )
                for i, row in enumerate(controls)
            ]
            return ActionChunk(actions, control_hz=self.info.control_hz, inference_latency_s=latency)

        if mode == "action_chunk":
            raw_actions = data.get("actions")
            controls = validate_plan(raw_actions, self.info.action_space)
            finish = bool(data.get("finish", False))
            self.attempts += 1
            note = {"mode": "action_chunk", "chunk_length": len(controls), "finish": finish}
            self.history.append(note)
            self.emit("tool_call", note)
            actions = [
                Action(
                    row,
                    {
                        "operation": "vla_chunk",
                        "skill_end": i == len(controls) - 1,
                        "openocto_finish": finish and i == len(controls) - 1,
                    },
                )
                for i, row in enumerate(controls)
            ]
            return ActionChunk(actions, control_hz=self.info.control_hz, inference_latency_s=latency)

        raise TechnicalAbort(f"vla_unsupported_mode:{mode}")

    def on_trial_end(self, record, log_dir, run_id) -> None:
        record.metadata.update(
            {
                "provider": "vla-http",
                "model_calls": self.calls,
                "http_requests": self.calls,
                "successful_model_responses": self.successful_responses,
                "manipulation_attempts": self.attempts,
                "recovery_actions": self.recovery_actions,
                "inference_seconds": self.inference_seconds,
                "api_cost_usd": None,
                "estimated_cost_usd": 0.0 if self.local else None,
            }
        )
        record.policy_transcript = self.transcript()

    def transcript(self) -> list[dict[str, Any]]:
        return list(self.history)

    def transcript_delta(self) -> list[dict[str, Any]]:
        result = self.history[self._delta:]
        self._delta = len(self.history)
        return result

    def close(self) -> None:
        self._client.close()
