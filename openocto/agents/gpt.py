"""A small visual grounding Policy on Inspect Robots' public Responses client.

The upstream agent's standard toolset exposes joint/Cartesian targets and has
no public custom-tool hook. This adapter changes only that tool surface; the
upstream client, ActionChunk scheduler, lifecycle, approver and logs remain.
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np
from inspect_robots import Action, ActionChunk, Observation, PolicyBase, PolicyConfig, PolicyInfo
from inspect_robots.errors import ConfigError
from inspect_robots_agent import Provider, ResponsesClient, png_data_url

from openocto.config import Settings
from openocto.agents.contracts import (TechnicalAbort, public_observation, redact, resolve_capability, validate_plan)
from openocto.perception import RGBDFrame, VisualTarget, ground_target


class MeteredTransport(httpx.BaseTransport):
    """Meter real HTTP attempts; upstream 0.28 drops Responses usage metadata.

    It also adds the documented Responses max_output_tokens field because the
    pinned public client does not yet expose it. No headers are retained.
    """

    def __init__(self, max_output_tokens: int, inner: httpx.BaseTransport | None = None, *, reasoning_effort: str | None = None):
        self.inner = inner or httpx.HTTPTransport()
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.calls = 0
        self.usage: dict[str, int] = {}
        self.last_status: int | None = None

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "api.openai.com" or request.url.path != "/v1/responses":
            raise RuntimeError("OpenOcto permits only the official OpenAI Responses endpoint")
        body = json.loads(request.content)
        body["max_output_tokens"] = self.max_output_tokens
        model = str(body.get("model", "")).removeprefix("openai/")
        if self.reasoning_effort is not None and model.startswith(("gpt-5", "gpt-6")):
            body["reasoning"] = {"effort": self.reasoning_effort}
        body["parallel_tool_calls"] = False
        for tool in body.get("tools", []):
            if tool.get("type") == "function":
                tool["strict"] = True
        headers = dict(request.headers)
        headers.pop("content-length", None)
        bounded = httpx.Request(request.method, request.url, headers=headers, json=body, extensions=request.extensions)
        self.calls += 1
        response = self.inner.handle_request(bounded)
        response.read()
        self.last_status = response.status_code
        if response.status_code == 200:
            usage = response.json().get("usage", {})
            for name in ("input_tokens", "output_tokens", "total_tokens"):
                value = usage.get(name)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    self.usage[name] = self.usage.get(name, 0) + value
        return response

    def close(self) -> None:
        self.inner.close()


def tool_schemas(capabilities=None) -> list[dict[str, Any]]:
    if capabilities is None:
        from openocto.scenarios import get_scenario
        capabilities = get_scenario().capabilities
    target = VisualTarget.model_json_schema()
    target["properties"]["bbox"] = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
    target["properties"]["point"] = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
    result = []
    for capability in capabilities:
        properties = {"explanation": {"type": "string", "maxLength": 500}}
        if capability.requires_target:
            properties["target"] = target
        result.append({"type": "function", "function": {
            "name": capability.name, "description": capability.description,
            "parameters": {"type": "object", "properties": properties,
                           "required": list(properties), "additionalProperties": False}}})
    return result


SYSTEM_PROMPT = """You operate a simulated arm through visual selection and safe manipulation skills.
Use exactly one tool call per response. Choose the object, order, and destination
from the camera images and the user's instruction. Coordinates are normalized
[0,1], origin top-left, x right, y down; bbox=[left,top,right,bottom], point=[x,y]
inside that box. Use only the available capabilities and follow their selection
guidance. Do not infer hidden object coordinates or ask for them.
After a failed manipulation, inspect the new image and feedback, then retry or
change your strategy. There is no fixed manipulation retry count. Low-level
control steps consume the action budget; observe/status calls still consume real
simulation steps. Infrastructure guards can terminate pathological tool loops.
The environment pauses while you reason. Explain each decision briefly in the
tool's explanation field. Do not provide private reasoning. Use the finishing capability once you
judge the user's request complete; an independent evaluator decides the result.
"""


class VisualPolicy(PolicyBase):
    """GPT decides image targets; calibrated depth and a generic skill plan motion."""

    def __init__(
        self, settings: Settings, *, frame: Callable[[], RGBDFrame],
        plan: Callable[[str, Any], np.ndarray], checkpoint: Callable[[], None] = lambda: None,
        emit: Callable[[str, dict], None] = lambda *_: None, client: Any | None = None,
        capabilities=None, policy_guidance: str | None = None,
    ):
        self.settings, self.frame, self.plan = settings, frame, plan
        if capabilities is None or policy_guidance is None:
            from openocto.scenarios import get_scenario
            spec = get_scenario(settings.scenario_id)
            capabilities = spec.capabilities if capabilities is None else capabilities
            policy_guidance = spec.policy_guidance if policy_guidance is None else policy_guidance
        self.capabilities, self.policy_guidance = tuple(capabilities), policy_guidance
        self.checkpoint, self.emit = checkpoint, emit
        self.config = PolicyConfig()
        self.transport: MeteredTransport | None = None
        self._owns_client = client is None
        if client is None:
            if not settings.allow_paid_api:
                raise ConfigError("Paid OpenAI API execution is disabled; explicit expense authorization is required")
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ConfigError("OPENAI_API_KEY is not configured; live GPT execution is blocked")
            model = settings.model.removeprefix("openai/")
            if not re.fullmatch(r"gpt-[A-Za-z0-9._-]+", model) or key in model:
                raise ConfigError("Configure an official GPT model identifier")
            self.transport = MeteredTransport(settings.max_output_tokens, reasoning_effort=settings.reasoning_effort)
            client = ResponsesClient(Provider("https://api.openai.com/v1", key, model, "responses"), timeout_s=settings.api_timeout_seconds, max_retries=1, transport=self.transport)
        self.client = client
        self.messages: list[dict[str, Any]] = []
        self.calls = self.attempts = self.recovery_actions = 0
        self.successful_responses = 0
        self.inference_seconds = 0.0
        self.no_progress_calls = 0
        self.pending: tuple[str, str] | None = None
        self._delta = 0

    def bind(self, embodiment_info) -> None:
        self.info = PolicyInfo("openocto/gpt-visual", embodiment_info.action_space, embodiment_info.observation_space, embodiment_info.control_hz, self.settings.model)

    def reset(self, scene) -> None:
        # Scene target and metadata are deliberately never inspected.
        self.messages = [{"role": "system", "content": redact(SYSTEM_PROMPT + "\n" + self.policy_guidance)}, {"role": "user", "content": redact(scene.instruction)}]
        self.calls = self.attempts = self.recovery_actions = self.no_progress_calls = 0
        self.successful_responses = 0
        self.inference_seconds = 0.0
        self.pending = None
        self._delta = 0

    def _tool_result(self, call_id: str, result: dict) -> None:
        safe = redact(result)
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(safe, allow_nan=False)})
        self.emit("tool_result", safe)

    def _complete_pending(self, observation: Observation) -> None:
        if self.pending:
            call_id, operation = self.pending
            self._tool_result(call_id, {"operation": operation, **public_observation(observation)})
            self.pending = None

    def act(self, observation: Observation) -> ActionChunk:
        self.checkpoint()
        self._complete_pending(observation)
        image = observation.images.get("rgb")
        if image is None:
            raise TechnicalAbort("camera_unavailable")
        state = public_observation(observation)
        state["control_step_budget"] = self.settings.control_step_budget
        state["remaining_control_steps"] = max(0, self.settings.control_step_budget - state["control_steps"])
        self.messages.append({"role": "user", "content": [{"type": "text", "text": json.dumps(state, allow_nan=False)}, {"type": "image_url", "image_url": {"url": png_data_url(image)}}]})
        while True:
            self.checkpoint()
            if self.calls >= self.settings.max_model_calls:
                raise TechnicalAbort("model_call_guard: infrastructure limit; no benchmark verdict")
            if self.no_progress_calls >= self.settings.max_no_progress_calls:
                raise TechnicalAbort("no_progress_tool_loop: infrastructure guard; no benchmark verdict")
            self.emit("status", {"state": "waiting_for_gpt", "model_calls": self.calls, "control_steps": state["control_steps"]})
            start = time.monotonic()
            self.calls += 1
            try:
                message = self.client.complete(self.messages, tool_schemas(self.capabilities))
            except Exception as exc:
                # Provider bodies/errors can contain arbitrary echoed prompt text.
                # Keep the category, never raw transport headers or error bodies.
                status = self.transport.last_status if self.transport else None
                raise TechnicalAbort(f"openai_api_error:{type(exc).__name__}:http={status}") from None
            finally:
                self.inference_seconds += time.monotonic() - start
            self.checkpoint()
            self.successful_responses += 1
            self.messages.append(redact(message.raw()))
            self.emit("model_response", {"content": redact(message.content), "model_calls": self.calls, "inference_seconds": self.inference_seconds, "gpt_inference_seconds": self.inference_seconds})
            if len(message.tool_calls) != 1:
                for call in message.tool_calls:
                    self._tool_result(call.id, {"error": "Use exactly one tool per response; no requested operation executed"})
                if not message.tool_calls:
                    self.messages.append({"role": "user", "content": "Use exactly one tool call to act, observe, or finish."})
                self.no_progress_calls += 1
                continue
            call = message.tool_calls[0]
            try:
                args = json.loads(call.arguments)
                if not isinstance(args, dict) or not isinstance(args.get("explanation"), str) or len(args["explanation"]) > 500:
                    raise ValueError("Provide a concise explanation string (maximum 500 characters)")
                capability = resolve_capability(self.capabilities, call.name)
                allowed = {"explanation", "target"} if capability.requires_target else {"explanation"}
                if set(args) != allowed:
                    raise ValueError("Unexpected or missing tool arguments")
                position = None
                if capability.requires_target:
                    target = VisualTarget.model_validate(args["target"])
                    rgbd = self.frame()
                    grounded = ground_target(rgbd, target)
                    if grounded.confidence < 0.5:
                        raise ValueError("Depth confidence is low; observe and select a clear interior surface")
                    position = grounded.position
                    cal = rgbd.calibration
                    self.emit("visual_grounding", {"control_steps": state["control_steps"], "target": target.model_dump(mode="json"), "measured_depth_metres": grounded.depth, "pixel": grounded.pixel, "confidence": grounded.confidence, "estimated_world_position": grounded.position, "camera": {"width": cal.width, "height": cal.height, "fx": cal.fx, "fy": cal.fy, "cx": cal.cx, "cy": cal.cy, "world_from_camera": cal.world_from_camera.tolist()}})
                operation = capability.operation
                controls = validate_plan(self.plan(operation, position), self.info.action_space)
            except TechnicalAbort:
                raise
            except (ValueError, KeyError, TypeError) as exc:
                self._tool_result(call.id, {"error": redact(str(exc))})
                self.no_progress_calls += 1
                continue
            self.emit("tool_call", {"operation": operation, "arguments": redact(args), "planned_control_steps": len(controls)})
            if capability.manipulation:
                self.attempts += 1
                if state["feedback"].get("code") in {"failed", "grasp_failed", "empty_gripper", "unreachable", "position_not_reached"}:
                    self.recovery_actions += 1
                self.no_progress_calls = 0
            else:
                self.no_progress_calls += 1
            actions = [Action(row, {"operation": operation, "skill_end": i == len(controls) - 1, **({"openocto_finish": True} if capability.terminal and i == len(controls) - 1 else {})}) for i, row in enumerate(controls)]
            self.pending = (call.id, operation)
            self.emit("status", {"state": "executing", "model_calls": self.calls, "manipulation_attempts": self.attempts})
            return ActionChunk(actions, control_hz=self.info.control_hz, inference_latency_s=time.monotonic() - start)

    def on_trial_end(self, record, log_dir, run_id) -> None:
        if record.steps:
            self._complete_pending(record.steps[-1].result.observation)
        record.metadata.update({"model_calls": self.transport.calls if self.transport else self.calls, "policy_turns": self.calls, "successful_model_responses": self.successful_responses, "manipulation_attempts": self.attempts, "recovery_actions": self.recovery_actions, "gpt_inference_seconds": self.inference_seconds, "token_usage": dict(self.transport.usage) if self.transport else None, "api_cost_usd": None})
        record.policy_transcript = self.transcript()

    def transcript(self) -> list[dict]:
        result = copy.deepcopy(self.messages)
        for msg in result:
            if isinstance(msg.get("content"), list):
                msg["content"] = [part if part.get("type") == "text" else {"type": "image_reference", "note": "actual camera frame stored in experiment artifacts"} for part in msg["content"]]
        return redact(result)

    def transcript_delta(self) -> list[dict]:
        result = self.transcript()[self._delta:]
        self._delta = len(self.messages)
        return result

    def close(self) -> None:
        if self._owns_client:
            self.client.close()
