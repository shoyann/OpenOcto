"""Interruptible visual-command bridge for a real external assistant session.

No model API, classifier, object identity lookup or scripted sorting order lives
here. An external assistant must inspect the actual RGB frame and submit each
image-space operation. The same calibrated depth and physical skills execute it.
"""
from __future__ import annotations

import copy
import hashlib
import queue
import threading
import time
import uuid
from typing import Any, Callable

import numpy as np
from inspect_robots import Action, ActionChunk, Observation, PolicyBase, PolicyConfig, PolicyInfo

from openocto.agents.contracts import TechnicalAbort, public_observation, redact, resolve_capability, validate_plan
from openocto.config import Settings
from openocto.perception import RGBDFrame, VisualTarget, ground_target


class ExternalDecisionBridge:
    """One outstanding observation and one accepted command, bound by request ID."""

    def __init__(self, checkpoint: Callable[[], None]):
        self.checkpoint = checkpoint
        self._lock = threading.Lock()
        self._queue: queue.Queue[dict] = queue.Queue(maxsize=1)
        self._snapshot: dict | None = None

    def reset(self) -> None:
        with self._lock:
            self._snapshot = None
            while not self._queue.empty():
                self._queue.get_nowait()

    def publish(self, public: dict) -> dict:
        with self._lock:
            if not self._queue.empty():
                raise RuntimeError("An unconsumed external command is pending")
            self._snapshot = {
                **copy.deepcopy(redact(public)),
                "request_id": uuid.uuid4().hex,
                "awaiting_decision": True,
                "state": "waiting_for_operator",
            }
            return copy.deepcopy(self._snapshot)

    def snapshot(self) -> dict | None:
        with self._lock:
            return copy.deepcopy(self._snapshot)

    def submit_action(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Action must be a JSON object")
        with self._lock:
            current = self._snapshot
            if current is None or not current.get("awaiting_decision"):
                raise ValueError("No external visual decision is currently requested")
            if payload.get("request_id") != current["request_id"]:
                raise ValueError("Stale observation: inspect the current frame and request ID")
            self._queue.put_nowait(copy.deepcopy(redact(payload)))
            current["awaiting_decision"] = False
            current["state"] = "command_queued"
            return {"accepted": True, "request_id": current["request_id"]}

    def wait_for_action(self) -> dict:
        while True:
            self.checkpoint()
            try:
                command = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            self.checkpoint()
            with self._lock:
                if self._snapshot:
                    self._snapshot["state"] = "executing"
            return command

    def close(self) -> None:
        with self._lock:
            if self._snapshot:
                self._snapshot["awaiting_decision"] = False
                self._snapshot["state"] = "closed"


class ExternalPolicy(PolicyBase):
    """Public RGB + queued visual decisions -> ordinary Inspect ActionChunks."""

    config = PolicyConfig()

    def __init__(self, settings: Settings, *, frame: Callable[[], RGBDFrame], plan: Callable[[str, Any], np.ndarray], bridge: ExternalDecisionBridge, emit: Callable[[str, dict], None] = lambda *_: None, capabilities=None, policy_guidance: str | None = None, scenario_revision: str | None = None):
        self.settings, self.frame, self.plan = settings, frame, plan
        if capabilities is None or policy_guidance is None or scenario_revision is None:
            from openocto.scenarios import get_scenario
            spec = get_scenario(settings.scenario_id)
            capabilities = spec.capabilities if capabilities is None else capabilities
            policy_guidance = spec.policy_guidance if policy_guidance is None else policy_guidance
            scenario_revision = spec.revision if scenario_revision is None else scenario_revision
        self.capabilities, self.policy_guidance = tuple(capabilities), policy_guidance
        self.scenario_revision = scenario_revision
        self.bridge, self.emit = bridge, emit
        self.calls = 0  # HTTP/model API calls; deliberately never external decisions.
        self.successful_responses = 0
        self.inference_seconds = 0.0
        self.external_decisions = self.attempts = self.recovery_actions = 0
        self.external_waiting_seconds = 0.0
        self.no_progress_commands = 0
        self.messages: list[dict] = []
        self.instruction = ""
        self._pending: str | None = None
        self._delta = 0

    def bind(self, info) -> None:
        operator = redact(self.settings.external_operator_model or "unspecified")
        self.info = PolicyInfo("openocto/external-visual-assistant", info.action_space, info.observation_space, info.control_hz, "codex-session/external/" + operator)

    def reset(self, scene) -> None:
        # Scene target/metadata never cross the external observation boundary.
        self.instruction = redact(scene.instruction)
        self.bridge.reset()
        self.external_decisions = self.attempts = self.recovery_actions = 0
        self.external_waiting_seconds = 0.0
        self.no_progress_commands = 0
        self.messages = [{"role": "user", "content": self.instruction}]
        self._pending = None
        self._delta = 0

    def _complete_pending(self, observation: Observation) -> None:
        if self._pending:
            result = {"operation": self._pending, **public_observation(observation)}
            self.messages.append({"role": "tool", "content": redact(result)})
            self.emit("tool_result", result)
            self._pending = None

    def act(self, observation: Observation) -> ActionChunk:
        self.bridge.checkpoint()
        self._complete_pending(observation)
        rgb = observation.images.get("rgb")
        if rgb is None:
            raise TechnicalAbort("camera_unavailable")
        public = {
            **public_observation(observation), "instruction": self.instruction,
            "scenario_id": self.settings.scenario_id, "scenario_revision": self.scenario_revision,
            "capabilities": [c.public_dict() for c in self.capabilities],
            "policy_guidance": self.policy_guidance,
            "coordinate_convention": "normalized [0,1], top-left origin; bbox=[left,top,right,bottom], point=[x,y]",
            "image": {"width": rgb.shape[1], "height": rgb.shape[0], "sha256": hashlib.sha256(rgb.tobytes()).hexdigest()},
            "control_step_budget": self.settings.control_step_budget,
            "remaining_control_steps": max(0, self.settings.control_step_budget - int(observation.extra.get("env_step", observation.extra.get("control_steps", 0)))),
        }
        last_error = None
        while True:
            self.bridge.checkpoint()
            if self.no_progress_commands >= self.settings.max_no_progress_calls:
                raise TechnicalAbort("external_no_progress_tool_loop")
            snapshot = self.bridge.publish({**public, "external_decisions": self.external_decisions, "last_error": last_error})
            self.messages.append({"role": "user", "content": snapshot})
            self.emit("status", {"state": "waiting_for_operator", "request_id": snapshot["request_id"], "control_steps": public["control_steps"], "external_decisions": self.external_decisions})
            start = time.perf_counter()
            try:
                payload = self.bridge.wait_for_action()
            finally:
                self.external_waiting_seconds += time.perf_counter() - start
            self.external_decisions += 1
            self.messages.append({"role": "assistant", "source": "external_visual_session", "content": redact(payload)})
            try:
                capability = resolve_capability(self.capabilities, payload.get("operation"))
                operation = capability.operation
                explanation = payload.get("explanation")
                if not isinstance(explanation, str) or not 1 <= len(explanation) <= 500:
                    raise ValueError("Provide a concise explanation of 1 to 500 characters")
                allowed = {"request_id", "operation", "explanation", "target", "start_target", "end_target"}
                if set(payload) - allowed:
                    raise ValueError("Unexpected command fields; only visual targets are accepted")
                position: Any = None
                if operation == "push":
                    st = VisualTarget.model_validate(payload.get("start_target"))
                    et = VisualTarget.model_validate(payload.get("end_target"))
                    rgbd = self.frame()
                    g0 = ground_target(rgbd, st)
                    g1 = ground_target(rgbd, et)
                    if min(g0.confidence, g1.confidence) < 0.5:
                        raise ValueError("Unreliable depth; select clear visible start and end targets")
                    position = (g0.position, g1.position)
                    cal = rgbd.calibration
                    for role, tgt, grd in (("push_start", st, g0), ("push_end", et, g1)):
                        self.emit("visual_grounding", {"source": "external_visual_session", "role": role, "control_steps": public["control_steps"], "target": tgt.model_dump(mode="json"), "measured_depth_metres": grd.depth, "pixel": grd.pixel, "confidence": grd.confidence, "estimated_world_position": grd.position, "camera": {"width": cal.width, "height": cal.height, "fx": cal.fx, "fy": cal.fy, "cx": cal.cx, "cy": cal.cy, "world_from_camera": cal.world_from_camera.tolist()}})
                elif capability.requires_target:
                    target = VisualTarget.model_validate(payload.get("target"))
                    rgbd = self.frame()
                    grounded = ground_target(rgbd, target)
                    if grounded.confidence < 0.5:
                        raise ValueError("Unreliable depth; select a clear visible target interior")
                    position = grounded.position
                    cal = rgbd.calibration
                    self.emit("visual_grounding", {"source": "external_visual_session", "control_steps": public["control_steps"], "target": target.model_dump(mode="json"), "measured_depth_metres": grounded.depth, "pixel": grounded.pixel, "confidence": grounded.confidence, "estimated_world_position": grounded.position, "camera": {"width": cal.width, "height": cal.height, "fx": cal.fx, "fy": cal.fy, "cx": cal.cx, "cy": cal.cy, "world_from_camera": cal.world_from_camera.tolist()}})
                elif payload.get("target") is not None:
                    raise ValueError("This operation does not accept a target")
                controls = validate_plan(self.plan(operation, position), self.info.action_space)
            except TechnicalAbort:
                raise
            except (ValueError, KeyError, TypeError) as exc:
                last_error = redact(str(exc))
                self.messages.append({"role": "tool", "content": {"error": last_error}})
                self.emit("tool_result", {"error": last_error, "request_id": payload.get("request_id")})
                self.no_progress_commands += 1
                continue
            self.emit("tool_call", {"source": "external_visual_session", "operation": operation, "arguments": redact(payload), "planned_control_steps": len(controls), "external_decisions": self.external_decisions, "external_waiting_seconds": self.external_waiting_seconds})
            if capability.manipulation:
                self.attempts += 1
                self.no_progress_commands = 0
                if public["feedback"].get("code") in {"failed", "grasp_failed", "empty_gripper", "unreachable", "position_not_reached"}:
                    self.recovery_actions += 1
            else:
                self.no_progress_commands += 1
            actions = [Action(row, {"operation": operation, "skill_end": i == len(controls) - 1, "openocto_finish": capability.terminal and i == len(controls) - 1}) for i, row in enumerate(controls)]
            self._pending = operation
            self.emit("status", {"state": "executing", "external_decisions": self.external_decisions, "external_waiting_seconds": self.external_waiting_seconds, "manipulation_attempts": self.attempts})
            # Human/session transport wait is NOT GPT API inference latency.
            return ActionChunk(actions, control_hz=self.info.control_hz)

    def on_trial_end(self, record, log_dir, run_id) -> None:
        if record.steps:
            self._complete_pending(record.steps[-1].result.observation)
        record.metadata.update({"model_calls": 0, "http_requests": 0, "decision_source": "codex-session/external", "external_operator_model": redact(self.settings.external_operator_model), "external_operator_provenance": "launch configuration; external session, no API response attestation", "external_decisions": self.external_decisions, "external_waiting_seconds": self.external_waiting_seconds, "manipulation_attempts": self.attempts, "recovery_actions": self.recovery_actions, "api_cost_usd": 0.0})
        record.policy_transcript = self.transcript()
        self.bridge.close()

    def transcript(self) -> list[dict]:
        return copy.deepcopy(redact(self.messages))

    def transcript_delta(self) -> list[dict]:
        result = self.transcript()[self._delta:]
        self._delta = len(self.messages)
        return result

    def close(self) -> None:
        self.bridge.close()
