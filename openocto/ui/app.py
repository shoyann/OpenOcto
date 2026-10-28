"""Loopback-only dashboard. Simulation and model work run outside request handlers."""

from __future__ import annotations

from collections import deque
from contextlib import asynccontextmanager
import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
import threading
import time
from typing import Annotated, Any, Literal
from urllib.parse import quote, urlparse

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from openocto.reporting.recorder import PUBLIC_CONFIG_KEYS, sanitize
from openocto.reporting.protocol import LEGACY_SEEDS
from openocto.reporting.inspection import compare_runs, inspect_run
from openocto.perception import VisualTarget
from openocto.scenarios import DEFAULT_SCENARIO_ID, get_scenario, list_scenarios


class StartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["benchmark", "sandbox", "engineering", "assistant"] = "engineering"
    scenario_id: str | None = Field(default=None, min_length=1, max_length=80)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    instruction: str = Field(default="", max_length=8000)
    model: str | None = Field(default=None, max_length=120)
    external_operator_model: str | None = Field(default=None, max_length=120)
    batch: bool = False
    viewer: bool = False


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario_id: str | None = Field(default=None, min_length=1, max_length=80)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_keys: list[Annotated[str, Field(min_length=1, max_length=1024)]] = Field(min_length=2, max_length=4)


class AssistantAction(BaseModel):
    """One image-grounded external decision, tied to the observed request."""

    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=1, max_length=160)
    operation: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]*$")
    target: VisualTarget | None = None
    explanation: str = Field(min_length=1, max_length=500)


_BRIDGE_KEYS = frozenset({"request_id", "awaiting_decision", "state", "instruction", "coordinate_convention",
                         "image", "robot", "feedback", "control_steps", "control_step_budget",
                         "remaining_control_steps", "external_decisions", "last_error",
                         "scenario_id", "scenario_revision", "capabilities", "policy_guidance"})
_BRIDGE_ROBOT_KEYS = frozenset({"joint_pos", "eef_pos", "gripper"})
_BRIDGE_FEEDBACK_KEYS = frozenset({"code", "grasp_detected", "aperture", "position_error", "operation", "message"})


class DashboardService:
    """Single active run. Cancel/pause signals are checked by the runtime."""

    def __init__(self, settings: Any = None):
        from openocto.config import Settings

        self.settings = settings or Settings.from_env()
        self._selected_settings = self.settings
        scenario = get_scenario(self.settings.scenario_id)
        self.output_dir = Path(self.settings.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._worker: threading.Thread | None = None
        self._control = None
        self._frame: bytes | None = None
        self._notes: deque[dict[str, Any]] = deque(maxlen=160)
        self._state: dict[str, Any] = {
            "state": "idle", "backend": scenario.backend, "seed": self.settings.seed,
            "scenario_id": scenario.id, "scenario_revision": scenario.revision, "scenario_name": scenario.name,
            "model": self.settings.model, "mode": self.settings.mode,
            "control_steps": 0, "model_calls": 0, "simulated_seconds": 0,
            "wall_seconds": 0, "inference_seconds": 0, "frame_version": 0,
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
            state["paid_api_enabled"] = bool(self.settings.allow_paid_api)
            state["output_dir"] = str(self.output_dir)
            safe = sanitize(state, tuple(filter(None, [os.environ.get("OPENAI_API_KEY")])))
            # This explicitly constructed boolean is safe; do not pass a secret
            # value through the otherwise strict key-name redaction rule.
            safe["api_key_configured"] = key_configured
            return safe

    def public_config(self) -> dict[str, Any]:
        """Reload restores the selected context, rather than startup defaults."""
        with self._lock:
            values = self._selected_settings.model_dump(mode="json")
        scenario = get_scenario(values["scenario_id"])
        return {**{key: value for key, value in values.items() if key in PUBLIC_CONFIG_KEYS},
                "scenario_id": scenario.id, "benchmark_instruction": scenario.instruction}

    def on_event(self, kind: str, payload: dict[str, Any]) -> None:
        safe = sanitize(payload, tuple(filter(None, [os.environ.get("OPENAI_API_KEY")])))
        with self._lock:
            for key in ("control_steps", "model_calls", "simulated_seconds", "wall_seconds",
                        "inference_seconds", "termination_reason", "success", "seed", "backend",
                        "backend_version", "high_level_attempts", "manipulation_attempts", "recovery_actions", "token_usage", "external_decisions", "external_waiting_seconds"):
                if key in safe:
                    self._state[key] = safe[key]
            if kind in {"status", "progress"} and "state" in safe and self._state["state"] not in {"cancelling", "paused"}:
                self._state["state"] = safe["state"]
            if kind == "benchmark_progress":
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
                            "model_calls", "simulated_seconds", "wall_seconds", "live_model") if k in safe}
                self._notes.append({"kind": kind, "payload": note})

    def on_frame(self, rgb: np.ndarray, sim_time: float) -> None:
        stream = BytesIO()
        Image.fromarray(np.asarray(rgb)).save(stream, format="PNG")
        with self._lock:
            self._frame = stream.getvalue()
            self._state["frame_version"] += 1
            self._state["simulated_seconds"] = sim_time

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
        # Whitelist again at the HTTP boundary, including nested containers.
        public = {key: value for key, value in snapshot.items() if key in _BRIDGE_KEYS}
        public["robot"] = {k: v for k, v in snapshot.get("robot", {}).items() if k in _BRIDGE_ROBOT_KEYS}
        public["feedback"] = {k: v for k, v in snapshot.get("feedback", {}).items() if k in _BRIDGE_FEEDBACK_KEYS}
        public["image"] = {k: v for k, v in snapshot.get("image", {}).items() if k in {"width", "height", "sha256"}}
        public["capabilities"] = [{k: v for k, v in capability.items()
                                   if k in {"name", "operation", "description", "requires_target", "manipulation", "terminal"}}
                                  for capability in snapshot.get("capabilities", []) if isinstance(capability, dict)]
        public.update(active=True, frame_version=frame_version,
                      frame_url=f"/api/frame.png?request_id={snapshot.get('request_id', '')}")
        return sanitize(public, tuple(filter(None, [os.environ.get("OPENAI_API_KEY")])))

    def submit_action(self, payload: AssistantAction) -> dict[str, Any]:
        with self._lock:
            if not self._active() or self._state.get("mode") != "assistant" or self._control is None:
                raise ValueError("No active external-assistant trial")
            control = self._control
        # The RunControl lock atomically rejects stale or already queued requests.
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
                      "viewer": request.viewer, "output_dir": self.output_dir}
            if request.model:
                values["model"] = request.model.strip()
            if request.external_operator_model:
                values["external_operator_model"] = request.external_operator_model.strip()
            settings = type(self.settings).model_validate({**self.settings.model_dump(), **values})
            self._selected_settings = settings
            self._control = RunControl()
            self._notes.clear()
            self._started = time.monotonic()
            self._state.update(state="starting", seed=settings.seed, mode=request.mode,
                               scenario_id=scenario.id, scenario_revision=scenario.revision, scenario_name=scenario.name,
                               backend=scenario.backend, control_step_budget=settings.control_step_budget,
                               model=settings.model, control_steps=0, model_calls=0,
                               simulated_seconds=0, inference_seconds=0, wall_seconds=0,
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
            result = operation(settings, control=self._control, on_event=self.on_event, on_frame=self.on_frame)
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
                values.update(control_step_budget=scenario.control_step_budget, physics_dt=scenario.physics_dt)
            self._selected_settings = type(self.settings).model_validate(values)
            self._state.update(state="resetting", control_steps=0, model_calls=0, simulated_seconds=0,
                               scenario_id=scenario.id, scenario_revision=scenario.revision, scenario_name=scenario.name,
                               seed=self._selected_settings.seed, backend=scenario.backend,
                               mode=self._selected_settings.mode, model=self._selected_settings.model,
                               backend_version=None, external_operator_model=None,
                               external_decisions=0, external_waiting_seconds=0, high_level_attempts=0,
                               control_step_budget=self._selected_settings.control_step_budget,
                               wall_seconds=0, inference_seconds=0, success=None,
                               termination_reason=None, result=None, batch=False, trial_index=None,
                               trial_count=None, manipulation_attempts=0, recovery_actions=0, token_usage=None)
            self._notes.clear()
            self._frame = None
            # Keep the revision monotonic: a polling client may miss the empty
            # reset interval and must still notice the next scenario's frame.
            self._control = None
            self._started = 0.0
            self._worker = threading.Thread(target=self._preview, name="openocto-scene-preview", daemon=True)
            self._worker.start()
        return self.status()

    def _preview(self) -> None:
        world = None
        try:
            settings = self._selected_settings
            world = get_scenario(settings.scenario_id).create_world(settings, render=True)
            self.on_frame(world.render(), 0.0)
        except Exception as exc:
            self.on_event("preview_error", {"error": f"{type(exc).__name__}: {exc}"})
        finally:
            if world is not None:
                world.close()
            with self._lock:
                self._state["state"] = "idle"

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
                    operator = f"OpenAI API / {result.get('model') or 'unspecified model'}"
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
                    items[-1].update(mode="benchmark batch", seed=", ".join(map(str, result.get("expected_seeds", LEGACY_SEEDS))), status=result.get("acceptance"),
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
            # Give the runtime a chance to persist the cancelled outcome and
            # close the physics/viewer resources before the server exits.
            await asyncio.to_thread(service._worker.join, service.settings.api_timeout_seconds + 15)

    app = FastAPI(title="OpenOcto scenarios", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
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
        return [{**scenario.public_dict(), "plugin": scenario_plugin_provenance(scenario.id)}
                for scenario in list_scenarios()]

    @app.get("/api/frame.png")
    def frame(request_id: str | None = None):
        if request_id is not None:
            snapshot = service.observation()
            if not snapshot.get("awaiting_decision") or snapshot.get("request_id") != request_id:
                raise HTTPException(409, "This decision frame is no longer current; read /api/observation again")
        pixels = service.frame_png()
        if pixels is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        return Response(pixels, media_type="image/png", headers={"Cache-Control": "no-store"})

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
        allowed = {".json", ".jsonl", ".html", ".png", ".mp4", ".rrd", ".eval", ".npz", ".txt"}
        if path.suffix not in allowed:
            raise HTTPException(404, "Artifact type not served")
        return FileResponse(path)

    return app


def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("The operator dashboard is local-only; use an authenticated tunnel for remote access")
    import uvicorn
    uvicorn.run(create_app(), host=host, port=port)
