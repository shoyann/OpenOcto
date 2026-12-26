"""Loopback-only OpenOcto Arena & control dashboard.

Simulation, suite execution, and model calls run outside request handlers.
All mutating endpoints enforce strict local-origin checks and zero secret exposure.
"""
from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
import asyncio
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from uuid import uuid4
import time
from typing import Annotated, Any, Literal
from urllib.parse import quote, urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from openocto.reporting.recorder import PUBLIC_CONFIG_KEYS, sanitize
from openocto.reporting.protocol import LEGACY_SEEDS
from openocto.reporting.inspection import compare_runs, inspect_run, resolve_run
from openocto.perception import VisualTarget
from openocto.scenarios import DEFAULT_SCENARIO_ID, get_scenario, list_scenarios


class StartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["benchmark", "sandbox", "engineering", "assistant"] = "engineering"
    scenario_id: str | None = Field(default=None, min_length=1, max_length=80)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    instruction: str = Field(default="", max_length=8000)
    provider: Literal["auto", "openai", "openai-chat", "anthropic", "gemini", "openrouter", "openai-compat", "vla-http"] | None = None
    model: str | None = Field(default=None, max_length=160)
    api_base_url: str | None = Field(default=None, max_length=320)
    external_operator_model: str | None = Field(default=None, max_length=120)
    perturbation_profile: Literal["nominal", "lighting_shift", "physics_drift", "camera_jitter", "stress_test"] | None = None
    max_usd_budget: float | None = Field(default=None, gt=0.0, le=10000.0)
    multiview: bool = False
    batch: bool = False
    viewer: bool = False


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario_id: str | None = Field(default=None, min_length=1, max_length=80)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_keys: list[Annotated[str, Field(min_length=1, max_length=1024)]] = Field(min_length=2, max_length=4)


class SuiteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    suite_id: str = Field(default="openocto-quick-v1", min_length=1, max_length=80)
    models: list[Annotated[str, Field(min_length=1, max_length=160)]] = Field(default_factory=lambda: ["engineering"], min_length=1, max_length=16)
    workers: int = Field(default=2, ge=1, le=8)
    max_usd_budget: float | None = Field(default=None, gt=0.0, le=10000.0)
    seeds_override: int | None = Field(default=None, ge=1, le=20)
    perturbations: list[Literal["nominal", "lighting_shift", "physics_drift", "camera_jitter", "stress_test"]] | None = None


class DatasetExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["sft", "dpo", "lerobot"] = "sft"
    include_failures: bool = False


class BundleCertifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_keys: list[Annotated[str, Field(min_length=1, max_length=1024)]] = Field(min_length=1, max_length=50)
    include_videos: bool = False


class SceneUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(min_length=3, max_length=180)
    content_base64: str = Field(min_length=4, max_length=35_000_000)
    scene_id: str | None = Field(default=None, max_length=64)
    name: str | None = Field(default=None, max_length=140)
    instruction: str | None = Field(default=None, max_length=4000)
    surface_material: str = Field(default="oak_wood", max_length=40)
    target_size_m: float = Field(default=0.064, gt=0.01, le=0.40)


class SceneComposeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    blueprint: dict[str, Any]


class SceneGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=2, max_length=2000)
    scene_id: str | None = Field(default=None, max_length=64)
    name: str | None = Field(default=None, max_length=140)


class DepthProbeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    frame_version: int | None = Field(default=None, ge=0)
    point: tuple[float, float]
    bbox: tuple[float, float, float, float] | None = None


class OrbitCameraRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario_id: str | None = Field(default=None, max_length=80)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    azimuth: float = Field(default=135.0, ge=-360.0, le=360.0)
    elevation: float = Field(default=-32.0, ge=-89.0, le=-5.0)
    distance: float = Field(default=1.15, ge=0.45, le=2.8)


class BattleCardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_key_a: str = Field(min_length=1, max_length=1024)
    run_key_b: str = Field(min_length=1, max_length=1024)


class AssistantAction(BaseModel):
    """One image-grounded external decision, tied to the observed request."""

    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=160)
    operation: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    target: VisualTarget | None = None
    start_target: VisualTarget | None = None
    end_target: VisualTarget | None = None
    explanation: str = Field(min_length=1, max_length=500)


_BRIDGE_KEYS = frozenset({"request_id", "awaiting_decision", "state", "instruction", "coordinate_convention",
                         "image", "robot", "feedback", "control_steps", "control_step_budget",
                         "remaining_control_steps", "external_decisions", "last_error",
                         "scenario_id", "scenario_revision", "capabilities", "policy_guidance"})
_BRIDGE_ROBOT_KEYS = frozenset({"joint_pos", "eef_pos", "gripper"})
_BRIDGE_FEEDBACK_KEYS = frozenset({"code", "grasp_detected", "aperture", "position_error", "operation", "message"})


def _all_env_secrets() -> tuple[str, ...]:
    return tuple(
        filter(
            None,
            (
                os.environ.get("OPENAI_API_KEY"),
                os.environ.get("ANTHROPIC_API_KEY"),
                os.environ.get("GEMINI_API_KEY"),
                os.environ.get("GOOGLE_API_KEY"),
                os.environ.get("OPENROUTER_API_KEY"),
                os.environ.get("OPENOCTO_COMPAT_API_KEY"),
                os.environ.get("OPENOCTO_VLA_API_KEY"),
            ),
        )
    )


class DashboardService:
    """Single active trial + background matrix suite runner. Cancel/pause checked at runtime."""

    def __init__(self, settings: Any = None):
        from openocto.config import Settings

        self.settings = settings or Settings.from_env()
        self._selected_settings = self.settings
        scenario = get_scenario(self.settings.scenario_id)
        self.output_dir = Path(self.settings.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._autoload_saved_scenes()
        self._lock = threading.RLock()
        self._worker: threading.Thread | None = None
        self._control = None
        self._suite_worker: threading.Thread | None = None
        self._suite_control = None
        self._suite_state: dict[str, Any] = {"active": False, "state": "idle", "completed": 0, "total": 0, "spent_usd": 0.0, "events": [], "summary": None, "error": None}
        self._frame: bytes | None = None
        self._aux_frames: dict[str, bytes] = {}
        self._last_rgbd: Any = None
        self._notes: deque[dict[str, Any]] = deque(maxlen=160)
        self._state: dict[str, Any] = {
            "state": "idle", "backend": scenario.backend, "seed": self.settings.seed,
            "scenario_id": scenario.id, "scenario_revision": scenario.revision, "scenario_name": scenario.name,
            "provider": getattr(self.settings, "provider", "auto"),
            "perturbation_profile": getattr(self.settings, "perturbation_profile", "nominal"),
            "model": self.settings.model, "mode": self.settings.mode,
            "control_steps": 0, "model_calls": 0, "simulated_seconds": 0,
            "wall_seconds": 0, "inference_seconds": 0, "estimated_cost_usd": None,
            "frame_version": 0, "latest_grounding": None,
            "control_step_budget": self.settings.control_step_budget,
            "termination_reason": None, "success": None, "result": None,
        }
        self._started = 0.0

    def status(self) -> dict[str, Any]:
        with self._lock:
            state = dict(self._state)
            state["active"] = bool(self._worker and self._worker.is_alive())
            state["controllable"] = state["active"] and self._control is not None
            state["has_frame"] = self._frame is not None
            if state["active"] and self._started:
                state["wall_seconds"] = time.monotonic() - self._started
            state["notes"] = list(self._notes)
            key_configured = bool(os.environ.get("OPENAI_API_KEY"))
            provider_keys = {
                "openai": key_configured,
                "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
                "gemini": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
                "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
            }
            state["paid_api_enabled"] = bool(self.settings.allow_paid_api)
            state["output_dir"] = str(self.output_dir)
            safe = sanitize(state, _all_env_secrets())
            # Explicitly constructed booleans only; never pass secrets through redaction keys.
            safe["api_key_configured"] = key_configured
            safe["provider_keys_configured"] = provider_keys
            return safe

    def public_config(self) -> dict[str, Any]:
        """Reload restores the selected context, rather than startup defaults."""
        with self._lock:
            values = self._selected_settings.model_dump(mode="json")
        scenario = get_scenario(values["scenario_id"])
        return {**{key: value for key, value in values.items() if key in PUBLIC_CONFIG_KEYS},
                "scenario_id": scenario.id, "benchmark_instruction": scenario.instruction}

    def on_event(self, kind: str, payload: dict[str, Any]) -> None:
        safe = sanitize(payload, _all_env_secrets())
        with self._lock:
            for key in ("control_steps", "model_calls", "simulated_seconds", "wall_seconds",
                        "inference_seconds", "termination_reason", "success", "seed", "backend",
                        "backend_version", "high_level_attempts", "manipulation_attempts", "recovery_actions",
                        "token_usage", "external_decisions", "external_waiting_seconds", "estimated_cost_usd", "provider"):
                if key in safe:
                    self._state[key] = safe[key]
            if "estimated_spent_usd" in safe:
                self._state["estimated_cost_usd"] = safe["estimated_spent_usd"]
            if kind == "visual_grounding":
                self._state["latest_grounding"] = safe
            if kind in {"status", "progress"} and "state" in safe and self._state["state"] not in {"cancelling", "paused"}:
                self._state["state"] = safe["state"]
            if kind == "benchmark_progress":
                self._clear_frames()
                self._state.update(trial_index=safe.get("trial_index"), trial_count=safe.get("trial_count"),
                                   control_steps=0, model_calls=0, simulated_seconds=0, inference_seconds=0)
            phases = {"model_request": "waiting_for_gpt", "model_start": "waiting_for_gpt",
                      "model_response": "running", "action": "running", "tool_call": "running",
                      "paused": "paused", "resumed": "running"}
            if kind in phases and self._state["state"] not in {"cancelling", "paused"}:
                self._state["state"] = phases[kind]
            if kind not in {"frame", "progress"}:
                note = safe
                if kind == "completed":
                    note = {k: safe[k] for k in ("status", "termination_reason", "success", "control_steps",
                            "model_calls", "simulated_seconds", "wall_seconds", "live_model", "estimated_cost_usd") if k in safe}
                self._notes.append({"kind": kind, "payload": note})

    def _clear_frames(self) -> None:
        # Caller holds the service lock. Versions remain monotonic across resets.
        self._frame = self._last_rgbd = None
        self._aux_frames.clear()
        self._state["latest_grounding"] = None

    def on_rgbd(self, frame, sim_time: float) -> None:
        self.on_frame(frame.rgb, sim_time, rgbd=frame)

    def on_frame(self, rgb: np.ndarray, sim_time: float, *, rgbd=None) -> None:
        stream = BytesIO()
        Image.fromarray(np.asarray(rgb)).save(stream, format="PNG")
        with self._lock:
            self._frame = stream.getvalue()
            self._last_rgbd = rgbd
            self._state["frame_version"] += 1
            self._state["simulated_seconds"] = sim_time

    def frame_snapshot(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self._frame, self._state["frame_version"]

    def frame_png(self) -> bytes | None:
        with self._lock:
            return self._frame

    def observation(self) -> dict[str, Any]:
        """The external agent's boundary. Never call status() here."""
        with self._lock:
            control = self._control
            active = self._active() and self._state.get("mode") == "assistant"
            frame_version = self._state["frame_version"]
        snapshot = control.bridge_observation() if active and control is not None else None
        if not snapshot:
            return {"active": bool(active), "awaiting_decision": False, "request_id": None,
                    "state": "initializing" if active else "inactive", "frame_version": frame_version,
                    "frame_url": "/api/frame.png"}
        public = {key: value for key, value in snapshot.items() if key in _BRIDGE_KEYS}
        public["robot"] = {k: v for k, v in snapshot.get("robot", {}).items() if k in _BRIDGE_ROBOT_KEYS}
        public["feedback"] = {k: v for k, v in snapshot.get("feedback", {}).items() if k in _BRIDGE_FEEDBACK_KEYS}
        public["image"] = {k: v for k, v in snapshot.get("image", {}).items() if k in {"width", "height", "sha256"}}
        public["capabilities"] = [{k: v for k, v in capability.items()
                                   if k in {"name", "operation", "description", "requires_target", "manipulation", "terminal"}}
                                  for capability in snapshot.get("capabilities", []) if isinstance(capability, dict)]
        public.update(active=True, frame_version=frame_version,
                      frame_url=f"/api/frame.png?request_id={snapshot.get('request_id', '')}")
        return sanitize(public, _all_env_secrets())

    def submit_action(self, payload: AssistantAction) -> dict[str, Any]:
        with self._lock:
            if not self._active() or self._state.get("mode") != "assistant" or self._control is None:
                raise ValueError("No active external-assistant trial")
            control = self._control
        ack = control.submit_action(payload.model_dump(mode="json", exclude_none=True))
        return {"accepted": bool(ack["accepted"]), "request_id": ack["request_id"]}

    def _active(self) -> bool:
        return bool(self._worker and self._worker.is_alive())

    def start(self, request: StartRequest) -> dict[str, Any]:
        from openocto.evaluation.runner import RunControl

        with self._lock:
            if self._active():
                raise ValueError("An experiment or scene reset is already active")
            if request.batch and request.mode != "benchmark":
                raise ValueError("The fixed-seed batch is available only in benchmark mode")
            scenario = get_scenario(request.scenario_id or self._selected_settings.scenario_id)
            if request.mode == "engineering" and scenario.engineering_policy_factory is None:
                raise ValueError(f"Scenario {scenario.id} does not support engineering mode; select an available mode")
            seed = request.seed if request.seed is not None else scenario.benchmark_seeds[0]
            if request.mode == "benchmark" and seed not in scenario.benchmark_seeds:
                raise ValueError(f"Benchmark seeds are fixed by {scenario.id}: {list(scenario.benchmark_seeds)}")
            instruction = scenario.instruction if request.mode in {"benchmark", "engineering", "assistant"} else request.instruction.strip()
            if request.mode == "sandbox" and not instruction:
                raise ValueError("Sandbox requires a nonempty instruction")
            use_configured_defaults = scenario.id == self.settings.scenario_id
            values = {"mode": request.mode, "scenario_id": scenario.id, "seed": seed, "instruction": instruction,
                      "control_step_budget": self.settings.control_step_budget if use_configured_defaults else scenario.control_step_budget,
                      "physics_dt": self.settings.physics_dt if use_configured_defaults else scenario.physics_dt,
                      "viewer": request.viewer, "multiview": request.multiview, "output_dir": self.output_dir}
            if request.provider:
                values["provider"] = request.provider
                if request.provider != self.settings.provider:
                    values.update(api_base_url=None, api_key_env=None)
            if request.model:
                values["model"] = request.model.strip()
            if request.api_base_url:
                if (request.provider or self.settings.provider) not in {"openai-compat", "vla-http"}:
                    raise ValueError("Custom URLs require an explicit compatible or VLA provider")
                values["api_base_url"] = request.api_base_url.strip()
                if values["api_base_url"] != self.settings.api_base_url:
                    values["api_key_env"] = None
            if request.perturbation_profile:
                values["perturbation_profile"] = request.perturbation_profile
            if request.max_usd_budget is not None:
                values["max_usd_budget"] = request.max_usd_budget
            if request.external_operator_model:
                values["external_operator_model"] = request.external_operator_model.strip()
            settings = type(self.settings).model_validate({**self.settings.model_dump(), **values})
            self._clear_frames()
            self._selected_settings = settings
            self._control = RunControl()
            self._notes.clear()
            self._started = time.monotonic()
            self._state.update(state="starting", seed=settings.seed, mode=request.mode,
                               scenario_id=scenario.id, scenario_revision=scenario.revision, scenario_name=scenario.name,
                               provider=settings.provider, perturbation_profile=settings.perturbation_profile,
                               backend=scenario.backend, control_step_budget=settings.control_step_budget,
                               model=settings.model, control_steps=0, model_calls=0,
                               simulated_seconds=0, inference_seconds=0, wall_seconds=0, estimated_cost_usd=None,
                               latest_grounding=None,
                               termination_reason=None, success=None, result=None, batch=request.batch, external_decisions=0,
                               backend_version=None, high_level_attempts=0, manipulation_attempts=0,
                               recovery_actions=0, token_usage=None, trial_index=None, trial_count=None,
                               external_operator_model=getattr(settings, "external_operator_model", None), external_waiting_seconds=0)
            self._worker = threading.Thread(target=self._run, args=(settings, request.batch),
                                            name="openocto-experiment", daemon=True)
            self._worker.start()
        return self.status()

    def _run(self, settings: Any, batch: bool) -> None:
        try:
            from openocto.evaluation.runner import run_benchmark, run_episode

            operation = run_benchmark if batch else run_episode
            result = operation(settings, control=self._control, on_event=self.on_event, on_frame=self.on_frame, on_rgbd=self.on_rgbd)
            with self._lock:
                self._state.update({k: result[k] for k in self._state if k in result})
                self._state["result"] = result
                self._state["state"] = result.get("status", "finished")
        except (KeyboardInterrupt, SystemExit):
            with self._lock:
                self._state.update(state="cancelled", termination_reason="operator_cancelled")
        except Exception as exc:
            self.on_event("technical_abort", {"error": f"{type(exc).__name__}: {exc}"})
            with self._lock:
                self._state.update(state="technical_abort", termination_reason="runtime_exception")
        finally:
            with self._lock:
                if not self._state.get("result") or "wall_seconds" not in self._state["result"]:
                    self._state["wall_seconds"] = time.monotonic() - self._started

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if not self._active() or self._control is None:
                raise ValueError("No running experiment to pause")
            self._control.paused.set()
            self._state["state"] = "paused"
        return self.status()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            if not self._active() or self._control is None:
                raise ValueError("No paused experiment to resume")
            self._control.paused.clear()
            self._state["state"] = "running"
        return self.status()

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            if not self._active() or self._control is None:
                raise ValueError("No active experiment to cancel")
            self._control.cancelled.set()
            self._control.paused.clear()
            self._state["state"] = "cancelling"
        return self.status()

    def reset(self, *, scenario_id: str | None = None, seed: int | None = None) -> dict[str, Any]:
        with self._lock:
            if self._active():
                raise ValueError("Cancel the running experiment before resetting")
            scenario = get_scenario(scenario_id or self._selected_settings.scenario_id)
            switched = scenario.id != self._selected_settings.scenario_id
            values = {**self._selected_settings.model_dump(), "scenario_id": scenario.id,
                      "seed": seed if seed is not None else scenario.benchmark_seeds[0] if switched else self._selected_settings.seed,
                      "instruction": scenario.instruction,
                      "mode": "engineering" if scenario.engineering_policy_factory is not None else "assistant"}
            if switched:
                values.update(control_step_budget=scenario.control_step_budget, physics_dt=scenario.physics_dt,
                              perturbation_profile="nominal")
            self._selected_settings = type(self.settings).model_validate(values)
            self._state.update(state="resetting", control_steps=0, model_calls=0, simulated_seconds=0,
                               scenario_id=scenario.id, scenario_revision=scenario.revision, scenario_name=scenario.name,
                               seed=self._selected_settings.seed, backend=scenario.backend,
                               provider=getattr(self._selected_settings, "provider", "auto"),
                               perturbation_profile=getattr(self._selected_settings, "perturbation_profile", "nominal"),
                               mode=self._selected_settings.mode, model=self._selected_settings.model,
                               backend_version=None, external_operator_model=None,
                               external_decisions=0, external_waiting_seconds=0, high_level_attempts=0,
                               control_step_budget=self._selected_settings.control_step_budget,
                               wall_seconds=0, inference_seconds=0, estimated_cost_usd=None, latest_grounding=None,
                               success=None, termination_reason=None, result=None, batch=False, trial_index=None,
                               trial_count=None, manipulation_attempts=0, recovery_actions=0, token_usage=None)
            self._notes.clear()
            self._clear_frames()
            self._control = None
            self._started = 0.0
            self._worker = threading.Thread(target=self._preview, name="openocto-scene-preview", daemon=True)
            self._worker.start()
        return self.status()

    def _autoload_saved_scenes(self) -> None:
        """Persist custom imported/generated 3D scenes across Arena restarts."""
        saved_dir = self.output_dir / "imported_scenes"
        if not saved_dir.is_dir():
            return
        from openocto.scenes import register_scene_from_path

        for path in sorted(saved_dir.glob("*.scene.json")):
            try:
                register_scene_from_path(path, overwrite=False)
            except Exception:
                continue

    def _preview(self) -> None:
        world = None
        try:
            settings = self._selected_settings
            world = get_scenario(settings.scenario_id).create_world(settings, render=True)
            if hasattr(world, "observe_rgbd"):
                rgbd = world.observe_rgbd()
                self.on_rgbd(rgbd, 0.0)
            else:
                self.on_frame(world.render(), 0.0)
            aux: dict[str, bytes] = {}
            if hasattr(world, "observe_camera"):
                for cam_name in ("front_iso", "wrist_rgb"):
                    try:
                        img = world.observe_camera(cam_name)
                        buf = BytesIO()
                        Image.fromarray(np.asarray(img)).save(buf, format="PNG")
                        aux[cam_name] = buf.getvalue()
                    except Exception:
                        pass
            with self._lock:
                self._aux_frames = aux
        except Exception as exc:
            self.on_event("preview_error", {"error": f"{type(exc).__name__}: {exc}"})
        finally:
            if world is not None:
                world.close()
            with self._lock:
                self._state["state"] = "idle"

    def aux_frame_png(self, camera_name: str) -> bytes | None:
        with self._lock:
            return self._aux_frames.get(camera_name)

    def probe_depth(self, req: DepthProbeRequest) -> dict[str, Any]:
        """Pure calibrated RGB-D 3D coordinate & workspace reachability probe (zero privileged lookup)."""
        from openocto.perception import ground_target

        with self._lock:
            rgbd = self._last_rgbd
            version = self._state["frame_version"]
        if req.frame_version is not None and req.frame_version != version:
            raise ValueError("Frame changed. Probe the current image again.")
        if rgbd is None:
            raise ValueError("No depth data for the displayed frame")
        u, v = req.point
        bbox = req.bbox or (max(0.0, u - 0.03), max(0.0, v - 0.03), min(1.0, u + 0.03), min(1.0, v + 0.03))
        try:
            target = VisualTarget(bbox=bbox, point=(u, v))
            grounded = ground_target(rgbd, target)
            x, y, z = grounded.position
            reachable = bool(0.26 <= x <= 0.74 and abs(y) <= 0.30 and -0.005 <= z <= 0.28)
            return {
                "valid": True,
                "reachable": reachable,
                "frame_version": version,
                "world_xyz": [round(x, 4), round(y, 4), round(z, 4)],
                "depth_m": round(grounded.depth, 4),
                "confidence": round(grounded.confidence, 4),
                "pixel": list(grounded.pixel),
            }
        except Exception as exc:
            return {"valid": False, "reachable": False, "error": str(exc)}

    def render_orbit_png(self, req: OrbitCameraRequest) -> bytes:
        """Render a live interactive 360-degree 3D MuJoCo camera view directly to PNG in-browser."""
        import mujoco

        with self._lock:
            base = self._selected_settings
        sid = req.scenario_id or base.scenario_id
        seed = req.seed if req.seed is not None else base.seed
        settings = type(base).model_validate(
            {**base.model_dump(), "scenario_id": sid, "seed": seed, "mode": "engineering", "render_width": 520, "render_height": 390}
        )
        world = get_scenario(sid).create_world(settings, render=True)
        try:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [0.46, 0.0, 0.06]
            cam.distance = float(req.distance)
            cam.azimuth = float(req.azimuth)
            cam.elevation = float(req.elevation)
            world.renderer.disable_depth_rendering()
            world.renderer.update_scene(world.data, camera=cam)
            rgb = world.renderer.render().copy()
            buf = BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            return buf.getvalue()
        finally:
            world.close()

    # ---- Parallel Suite Runner Management ----
    def _build_suite_config(self, req: SuiteRequest):
        from openocto.cli import _parse_model_spec
        from openocto.evaluation.suite import SuiteConfig

        return SuiteConfig(
            suite_id=req.suite_id,
            models=tuple(_parse_model_spec(m) for m in req.models),
            output_dir=self.output_dir / "suites",
            workers=req.workers,
            max_usd_budget=req.max_usd_budget,
            allow_paid_api=bool(self.settings.allow_paid_api),
            render_width=self.settings.render_width,
            render_height=self.settings.render_height,
            seeds_override=req.seeds_override,
            perturbation_override=tuple(req.perturbations) if req.perturbations else None,
        )

    def estimate_suite(self, req: SuiteRequest) -> dict[str, Any]:
        from openocto.evaluation.suite import estimate_suite

        return estimate_suite(self._build_suite_config(req))

    def start_suite(self, req: SuiteRequest) -> dict[str, Any]:
        from openocto.evaluation.runner import RunControl
        from openocto.evaluation.suite import build_trial_matrix

        with self._lock:
            if self._suite_worker and self._suite_worker.is_alive():
                raise ValueError("A benchmark suite job is already running")
            cfg = self._build_suite_config(req)
            total = len(build_trial_matrix(cfg))
            self._suite_control = RunControl()
            self._suite_state = {
                "active": True,
                "state": "running",
                "suite_id": req.suite_id,
                "completed": 0,
                "total": total,
                "spent_usd": 0.0,
                "events": [],
                "summary": None,
                "error": None,
            }
            self._suite_worker = threading.Thread(target=self._run_suite_thread, args=(cfg,), name="openocto-suite", daemon=True)
            self._suite_worker.start()
        return self.suite_status()

    def _run_suite_thread(self, cfg) -> None:
        from openocto.evaluation.suite import run_suite

        def on_progress(info: dict[str, Any]) -> None:
            with self._lock:
                self._suite_state["completed"] = info["completed"]
                self._suite_state["total"] = info["total"]
                self._suite_state["spent_usd"] = info["spent_usd"]
                events = list(self._suite_state["events"])
                events.append(info["latest"])
                self._suite_state["events"] = events[-50:]

        try:
            summary = run_suite(cfg, control=self._suite_control, on_progress=on_progress)
            with self._lock:
                state = ("cancelled" if summary.get("cancelled") else
                         "budget_halted" if summary.get("budget_halted") else
                         "incomplete" if summary.get("completed_slots", 0) < self._suite_state["total"] else "completed")
                self._suite_state.update(active=False, state=state, summary=summary,
                                         spent_usd=summary.get("spent_estimated_usd", 0.0))
        except Exception as exc:
            with self._lock:
                self._suite_state.update(active=False, state="error", error=f"{type(exc).__name__}: {exc}")

    def suite_status(self) -> dict[str, Any]:
        with self._lock:
            st = dict(self._suite_state)
            st["active"] = bool(self._suite_worker and self._suite_worker.is_alive())
            return sanitize(st, _all_env_secrets())

    def cancel_suite(self) -> dict[str, Any]:
        with self._lock:
            if not (self._suite_worker and self._suite_worker.is_alive()) or self._suite_control is None:
                raise ValueError("No running suite to cancel")
            self._suite_control.cancel()
            self._suite_state["state"] = "cancelling"
        return self.suite_status()

    def artifacts(self) -> list[dict[str, Any]]:
        items = []
        paths = (list(self.output_dir.rglob("result.json")) + list(self.output_dir.rglob("aggregate.json"))
                 + list(self.output_dir.rglob("external-aggregate.json")))
        for path in sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)[:100]:
            try:
                if not path.resolve().is_relative_to(self.output_dir) or any(part.startswith(".") for part in path.relative_to(self.output_dir).parts):
                    continue
                result = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(result, dict):
                    raise ValueError("Result must contain a JSON object")
                relative = path.parent.relative_to(self.output_dir).as_posix()
                is_batch = path.name == "aggregate.json"
                is_external_batch = path.name == "external-aggregate.json"
                report_name = "external-aggregate.html" if is_external_batch else "aggregate.html" if is_batch else "report.html"
                if result.get("mode") == "assistant":
                    operator = f"External assistant (Codex) / {result.get('external_operator_model') or 'unspecified model'}"
                elif result.get("mode") == "engineering":
                    operator = "Scripted engineering test"
                else:
                    prov = result.get("provider")
                    prov_label = "OpenAI API" if prov in (None, "openai") else f"{prov} API"
                    operator = f"{prov_label} / {result.get('model') or 'unspecified model'}"
                items.append({"run_id": path.parent.name, "run_key": relative,
                              "inspectable": not (is_batch or is_external_batch),
                              "verification": "unchecked" if not (is_batch or is_external_batch) else "derived report",
                              "mode": result.get("mode"),
                              "scenario_id": result.get("scenario_id", "lab001 (legacy)"),
                              "seed": result.get("seed"), "status": result.get("status"),
                              "success": result.get("success"), "live_model": result.get("live_model"),
                              "operator": operator,
                              "report_url": f"/artifacts/{quote(relative, safe='/')}/{report_name}",
                              "video_url": f"/artifacts/{quote(relative, safe='/')}/video.mp4" if result.get("video") else None,
                              "rerun_url": f"/artifacts/{quote(relative, safe='/')}/replay.rrd" if (path.parent / "replay.rrd").is_file() else None})
                if is_batch:
                    items[-1].update(mode="provider batch" if result.get("batch_kind") == "provider" else "benchmark batch", seed=", ".join(map(str, result.get("expected_seeds", LEGACY_SEEDS))), status=result.get("acceptance"),
                                     success=result.get("successes"))
                elif is_external_batch:
                    scored = result.get("scored_trials", 0)
                    successes = result.get("successes")
                    items[-1].update(mode="external assistant batch", seed=", ".join(map(str, result.get("expected_seeds", LEGACY_SEEDS))), status=result.get("status"),
                                     operator=result.get("title", "External assistant (Codex)"),
                                     success=f"{successes}/{scored} scored" if successes is not None else "not scored")
            except (ValueError, OSError):
                relative = path.parent.relative_to(self.output_dir).as_posix()
                items.append({"run_id": path.parent.name, "run_key": relative, "inspectable": path.name == "result.json",
                              "verification": "invalid JSON", "status": "artifact_invalid", "success": None,
                              "mode": None, "scenario_id": None, "operator": None, "seed": None,
                              "report_url": None, "video_url": None, "rerun_url": None})
        return items


def create_app(service: DashboardService | None = None) -> FastAPI:
    service = service or DashboardService()

    @asynccontextmanager
    async def lifespan(app):
        if isinstance(service, DashboardService):
            service.reset()
        yield
        if service._active() and service._control is not None:
            service._control.cancelled.set()
            service._control.paused.clear()
            await asyncio.to_thread(service._worker.join, service.settings.api_timeout_seconds + 15)

    app = FastAPI(title="OpenOcto Arena · Embodied AI Benchmark Infrastructure", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
    app.state.service = service
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                return Response("Cross-origin control requests are disabled", status_code=403)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")

    @app.get("/api/status")
    def status():
        return service.status()

    @app.get("/api/config")
    def config():
        if isinstance(service, DashboardService):
            return service.public_config()
        result = service.settings.model_dump(mode="json")
        scenario = get_scenario(result.get("scenario_id", DEFAULT_SCENARIO_ID))
        return {**{k: v for k, v in result.items() if k in PUBLIC_CONFIG_KEYS},
                "scenario_id": scenario.id, "benchmark_instruction": scenario.instruction}

    @app.get("/api/scenarios")
    def scenarios():
        from openocto.scenarios.plugins import scenario_plugin_provenance
        from openocto.scenarios.suites import scenario_taxonomy

        return [{**scenario.public_dict(), "plugin": scenario_plugin_provenance(scenario.id), "taxonomy": scenario_taxonomy(scenario.id)}
                for scenario in list_scenarios()]

    @app.get("/api/suites")
    def suites():
        from openocto.scenarios.suites import list_suites
        from openocto.worlds.perturbations import list_perturbation_profiles

        return {"suites": list_suites(), "perturbations": list_perturbation_profiles()}

    @app.get("/api/scenes/catalog")
    def scenes_catalog():
        from openocto.scenes.materials import MESH_PRESETS, SURFACE_MATERIALS
        from openocto.scenes.presets import BUILTIN_3D_PRESETS

        return {
            "surface_materials": list(SURFACE_MATERIALS),
            "mesh_presets": list(MESH_PRESETS),
            "supported_extensions": [".glb", ".gltf", ".obj", ".stl", ".xml", ".json"],
            "templates": [bp.model_dump(by_alias=True, mode="json") for bp in BUILTIN_3D_PRESETS],
        }

    scene_lock = threading.RLock()
    scene_dir = service.output_dir / "imported_scenes"

    def _compile_and_preview_scene(bp) -> dict[str, Any]:
        from openocto.scenes.compiler import (
            load_scene_scenario, register_compiled_scene, validate_scene_registration,
        )

        spec = load_scene_scenario(bp, base_dir=scene_dir)
        validate_scene_registration(spec, overwrite=True)
        # Settings validation looks up a registered ID. The candidate must stay
        # private until all camera previews have been rendered successfully.
        settings = service.settings.model_copy(update={
            "scenario_id": spec.id, "seed": spec.benchmark_seeds[0], "instruction": spec.instruction,
            "mode": "engineering", "render_width": 480, "render_height": 360,
            "physics_dt": spec.physics_dt, "control_step_budget": spec.control_step_budget,
            "perturbation_profile": "nominal",
        })
        previews: dict[str, str] = {}
        scene_dir.mkdir(parents=True, exist_ok=True)
        bp_file = scene_dir / f"{spec.id}.scene.json"
        with TemporaryDirectory(dir=scene_dir) as tmp:
            staging = Path(tmp)
            world = spec.create_world(settings, render=True)
            try:
                for camera, image in world.observe_multiview().items():
                    filename = f"{spec.id}_{camera}.png"
                    Image.fromarray(image).save(staging / filename, format="PNG")
                    previews[camera] = f"/artifacts/imported_scenes/{filename}"
                if not previews:
                    raise ValueError("The scene did not produce any camera views")
            finally:
                world.close()
            (staging / bp_file.name).write_text(bp.model_dump_json(by_alias=True, indent=2) + "\n", encoding="utf-8")
            with scene_lock:
                validate_scene_registration(spec, overwrite=True)
                backups: dict[Path, Path | None] = {}
                try:
                    for staged in sorted(staging.iterdir()):
                        target = scene_dir / staged.name
                        backup = staging / (staged.name + ".old") if target.exists() else None
                        if backup:
                            target.replace(backup)
                        backups[target] = backup
                        staged.replace(target)
                    register_compiled_scene(spec, overwrite=True)
                except Exception:
                    for target, backup in backups.items():
                        if backup:
                            backup.replace(target)
                        else:
                            target.unlink(missing_ok=True)
                    raise
        return {"scenario": spec.public_dict(), "blueprint_path": str(bp_file), "previews": previews}

    @app.post("/api/scenes/import-upload")
    def scenes_import_upload(payload: SceneUploadRequest):
        import base64
        import hashlib
        import re
        from openocto.scenes import SceneBlueprint, import_3d_asset_as_blueprint

        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(payload.filename).name)
        ext = Path(safe_name).suffix.lower()
        if ext not in {".glb", ".gltf", ".obj", ".stl", ".xml", ".json"}:
            raise HTTPException(400, f"Unsupported 3D file extension: {ext}")
        try:
            raw = base64.b64decode(payload.content_base64, validate=True)
            if ext == ".json":
                return _compile_and_preview_scene(SceneBlueprint.model_validate_json(raw))
            # Reusing a filename must never replace a previous scene's asset.
            asset_dir = scene_dir / "assets" / hashlib.sha256(raw).hexdigest()
            with scene_lock, TemporaryDirectory() as tmp:
                asset_dir.mkdir(parents=True, exist_ok=True)
                raw_path = asset_dir / safe_name
                new_asset = not raw_path.exists()
                try:
                    if new_asset:
                        raw_path.write_bytes(raw)
                    bp, _ = import_3d_asset_as_blueprint(
                        raw_path, scene_id=payload.scene_id or None, name=payload.name or None,
                        instruction=payload.instruction or None, surface_material=payload.surface_material,
                        target_size_m=payload.target_size_m, output_dir=tmp,
                    )
                    return _compile_and_preview_scene(bp)
                except Exception:
                    if new_asset:
                        raw_path.unlink(missing_ok=True)
                    raise
        except Exception as exc:
            raise HTTPException(409, f"3D scene import failed: {exc}") from exc

    @app.post("/api/scenes/compose")
    def scenes_compose(payload: SceneComposeRequest):
        from openocto.scenes import SceneBlueprint

        try:
            return _compile_and_preview_scene(SceneBlueprint.model_validate(payload.blueprint))
        except Exception as exc:
            raise HTTPException(409, f"3D scene compose failed: {exc}") from exc

    @app.post("/api/scenes/generate")
    def scenes_generate(payload: SceneGenerateRequest):
        from openocto.scenes import synthesize_scene_from_prompt

        try:
            bp = synthesize_scene_from_prompt(payload.prompt, scene_id=payload.scene_id or None, name=payload.name or None)
            res = _compile_and_preview_scene(bp)
            res["blueprint"] = bp.model_dump(by_alias=True, mode="json")
            return res
        except Exception as exc:
            raise HTTPException(409, f"3D scene generation failed: {exc}") from exc

    @app.get("/api/robots")
    def robots():
        from openocto.robots import list_robots

        return list_robots()

    @app.post("/api/probe-depth")
    def probe_depth(payload: DepthProbeRequest):
        try:
            return service.probe_depth(payload)
        except Exception as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/camera/{camera_name}.png")
    def aux_camera(camera_name: Literal["front_iso", "wrist_rgb"]):
        pixels = service.aux_frame_png(camera_name) if hasattr(service, "aux_frame_png") else None
        if pixels is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(pixels, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.post("/api/camera/orbit")
    def orbit_camera(payload: OrbitCameraRequest):
        try:
            pixels = service.render_orbit_png(payload)
            return Response(pixels, media_type="image/png", headers={"Cache-Control": "no-store"})
        except Exception as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/arena/battle-card")
    def battle_card(payload: BattleCardRequest):
        import html as html_lib

        try:
            a = inspect_run(service.output_dir, payload.run_key_a)
            b = inspect_run(service.output_dir, payload.run_key_b)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rel = f"exports/battle-{stamp}-{uuid4().hex[:12]}.html"
        out_path = service.output_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        def verdict(row: dict[str, Any]) -> str:
            outcome = row["outcome_verification"]
            if not (row["verification"]["valid"] and outcome["checked"] and outcome["valid"]):
                return "UNVERIFIED"
            if not outcome["scored"]:
                return "UNSCORED"
            return "PASS" if outcome["success"] else "FAIL"

        def fingerprint(row: dict[str, Any]) -> str | None:
            physics = row.get("physics") or {}
            if physics.get("physics_configuration_verified"):
                return physics.get("physics_fingerprint_sha256")
            return None

        same_physics = bool(fingerprint(a) and fingerprint(a) == fingerprint(b))
        comparable = same_physics and all(verdict(row) in {"PASS", "FAIL"} for row in (a, b))
        caption = ("Matching verified physics and scored outcomes" if comparable
                   else "Replay only · Comparison unverified")

        def col_html(row: dict[str, Any], side: str) -> str:
            r = row["result"]
            t = row.get("telemetry") or {}
            label = verdict(row)
            reason = f' ({html_lib.escape(str(r.get("status")))})' if label == "UNSCORED" else ""
            badge = f'<span class="{label.lower()}">{label}{reason}</span>'
            vid = f'<video controls preload="metadata" src="{html_lib.escape(row["artifacts"]["video.mp4"])}"></video>' if row["artifacts"].get("video.mp4") else "<p>No video recorded</p>"
            actor = r.get("external_operator_model") if r.get("mode") == "assistant" else (r.get("model") or r.get("mode"))
            metrics = ""
            if label in {"PASS", "FAIL"}:
                cost = f"${t['estimated_cost_usd']:.4f}" if t.get("estimated_cost_usd") is not None else "—"
                fail_tag = (t.get("failure") or {}).get("primary_category") or "none"
                metrics = (
                    f'<p>Progress: <b>{float(t.get("progress_score", 0))*100:.0f}%</b> · '
                    f'Safety: <b>{float(t.get("safety_score", 1))*100:.0f}%</b> · Cost: <b>{cost}</b> · '
                    f'Root cause: <code>{html_lib.escape(str(fail_tag))}</code></p>'
                )
            return (
                f'<div class="card"><h3>{side}: {html_lib.escape(str(actor))} {badge}</h3>{vid}'
                f'<p>Scenario: <b>{html_lib.escape(str(r.get("scenario_id")))}</b> · '
                f'Seed: <b>{html_lib.escape(str(r.get("seed")))}</b> · '
                f'Steps: <b>{html_lib.escape(str(r.get("control_steps")))}</b></p>{metrics}'
                f'<p><small>Physics SHA-256: <code>{(fingerprint(row) or "unverified")[:18]}…</code></small></p></div>'
            )

        page = (
            '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>OpenOcto Head-to-Head Arena Battle</title>'
            '<style>body{font-family:Inter,system-ui,sans-serif;background:#0a1117;color:#e0ebf2;margin:0;padding:28px}'
            '.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px;max-width:1360px;margin:auto}'
            '.card{background:#131f2a;border:1px solid #294052;border-radius:10px;padding:18px}video{width:100%;border-radius:6px;background:#000}'
            '.pass{background:#124436;color:#6ee7b7;padding:3px 9px;border-radius:999px;font-size:12px}.fail{background:#4c1d21;color:#fca5a5;padding:3px 9px;border-radius:999px;font-size:12px}'
            'h1{text-align:center;margin:0 0 8px}p.sub{text-align:center;color:#88a4b6;margin:0 0 22px}</style></head>'
            f'<body><h1>OpenOcto Arena · Head-to-Head Replay Battle</h1><p class="sub">{caption} · {stamp}</p>'
            f'<div class="grid">{col_html(a, "Model A")}{col_html(b, "Model B")}</div></body></html>'
        )
        out_path.write_text(page, encoding="utf-8")
        return {"battle_url": f"/artifacts/{rel}", "same_physics": same_physics, "comparable": comparable}

    @app.websocket("/ws/arena")
    async def arena_ws(ws: WebSocket):
        origin = ws.headers.get("origin")
        if origin and urlparse(origin).netloc != ws.headers.get("host"):
            await ws.close(code=1008)
            return
        await ws.accept()
        last_sig = ""
        try:
            while True:
                st = service.status()
                sig = f"{st.get('state')}|{st.get('frame_version')}|{st.get('control_steps')}|{st.get('model_calls')}|{len(st.get('notes', []))}|{st.get('termination_reason')}"
                if sig != last_sig:
                    await ws.send_json(st)
                    last_sig = sig
                await asyncio.sleep(0.15)
        except WebSocketDisconnect:
            return

    @app.get("/api/leaderboard")
    def leaderboard(include_engineering: bool = True, include_assistant: bool = True):
        from openocto.analytics.leaderboard import build_leaderboard

        return build_leaderboard(
            service.output_dir,
            include_engineering=include_engineering,
            include_assistant=include_assistant,
        )

    @app.post("/api/leaderboard/export")
    def leaderboard_export():
        from openocto.analytics.leaderboard import export_leaderboard

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        rel = f"exports/leaderboard-{stamp}"
        res = export_leaderboard(service.output_dir, service.output_dir / rel)
        return {
            "html_url": f"/artifacts/{rel}/leaderboard.html",
            "json_url": f"/artifacts/{rel}/leaderboard.json",
            "badge_url": f"/artifacts/{rel}/badge.svg",
            "verified_trial_count": res["leaderboard"]["verified_trial_count"],
        }

    @app.post("/api/suite/estimate")
    def suite_estimate(payload: SuiteRequest):
        try:
            return service.estimate_suite(payload)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/suite/start")
    def suite_start(payload: SuiteRequest):
        try:
            return service.start_suite(payload)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/suite/status")
    def suite_status():
        return service.suite_status()

    @app.post("/api/suite/cancel")
    def suite_cancel():
        try:
            return service.cancel_suite()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/datasets/export")
    def datasets_export(payload: DatasetExportRequest):
        from openocto.datasets import export_dpo_dataset, export_lerobot_dataset, export_sft_dataset

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if payload.format == "sft":
            rel = f"exports/openocto-sft-{stamp}.jsonl"
            res = export_sft_dataset(service.output_dir, service.output_dir / rel)
            return {**res, "download_url": f"/artifacts/{rel}"}
        if payload.format == "dpo":
            rel = f"exports/openocto-dpo-{stamp}.jsonl"
            res = export_dpo_dataset(service.output_dir, service.output_dir / rel)
            return {**res, "download_url": f"/artifacts/{rel}"}
        rel = f"exports/openocto-lerobot-{stamp}"
        res = export_lerobot_dataset(service.output_dir, service.output_dir / rel, success_only=not payload.include_failures)
        return {**res, "info_url": f"/artifacts/{rel}/meta/info.json"}

    @app.post("/api/bundle/certify")
    def bundle_certify(payload: BundleCertifyRequest):
        from openocto.analytics.leaderboard import export_evidence_bundle

        try:
            paths = [resolve_run(service.output_dir, k) for k in payload.run_keys]
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            rel = f"exports/openocto-evidence-{stamp}.zip"
            res = export_evidence_bundle(paths, service.output_dir / rel, include_videos=payload.include_videos)
            return {**res, "download_url": f"/artifacts/{rel}"}
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/frame.png")
    def frame(request_id: str | None = None):
        if request_id is not None:
            snapshot = service.observation()
            if not snapshot.get("awaiting_decision") or snapshot.get("request_id") != request_id:
                raise HTTPException(409, "This decision frame is no longer current; read /api/observation again")
        headers = {"Cache-Control": "no-store"}
        if hasattr(service, "frame_snapshot"):
            pixels, version = service.frame_snapshot()
            headers["X-Frame-Version"] = str(version)
        else:
            pixels = service.frame_png()
        if pixels is None:
            return Response(status_code=204, headers=headers)
        return Response(pixels, media_type="image/png", headers=headers)

    @app.post("/api/start")
    def start(payload: StartRequest):
        try:
            return service.start(payload)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/observation")
    @app.get("/api/assistant/observation", include_in_schema=False)
    def observation():
        return service.observation()

    @app.post("/api/action")
    @app.post("/api/assistant/action", include_in_schema=False)
    def action(payload: AssistantAction):
        try:
            return service.submit_action(payload)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/reset")
    def reset(payload: PreviewRequest | None = None):
        try:
            return service.reset(**payload.model_dump(exclude_none=True)) if payload else service.reset()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/run")
    def run_detail(run_key: str = Query(min_length=1, max_length=1024)):
        try:
            return inspect_run(service.output_dir, run_key)
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/api/compare")
    def compare(payload: CompareRequest):
        try:
            return compare_runs(service.output_dir, payload.run_keys)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/{operation}")
    def control(operation: Literal["pause", "resume", "cancel"]):
        try:
            return getattr(service, operation)()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/artifacts")
    def artifacts():
        return service.artifacts()

    @app.api_route("/artifacts/{relative_path:path}", methods=["GET", "HEAD"])
    def artifact(relative_path: str):
        root = service.output_dir.resolve()
        path = (root / relative_path).resolve()
        if not path.is_relative_to(root) or not path.is_file() or any(part.startswith(".") for part in Path(relative_path).parts):
            raise HTTPException(404, "Artifact not found")
        allowed = {".json", ".jsonl", ".html", ".png", ".mp4", ".rrd", ".eval", ".npz", ".txt", ".svg", ".zip", ".parquet"}
        if path.suffix not in allowed:
            raise HTTPException(404, "Artifact type not served")
        return FileResponse(path)

    return app


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("The operator dashboard is local-only; use an authenticated tunnel for remote access")
    import uvicorn
    uvicorn.run(create_app(), host=host, port=port)
