"""Thin OpenOcto composition of Inspect Robots eval, Task, Policy and sinks."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from inspect_robots import Scene, Target, Task, eval as inspect_eval
from inspect_robots.approver import ClampApprover
from inspect_robots.errors import ConfigError
from inspect_robots.logging.json_log import JsonLogSink
from inspect_robots.logging.sink import NullSink

from openocto.agents.external import ExternalDecisionBridge, ExternalPolicy
from openocto.agents.gpt import VisualPolicy
from openocto.agents.contracts import public_observation, redact
from openocto.agents.pricing import BudgetGuard, lookup_pricing
from openocto.agents.providers import is_loopback_url, provider_api_key, resolve_provider, validated_endpoint
from openocto.config import Settings
from openocto.scenarios import get_scenario
from openocto.evaluation.scoring import classify_outcome
from openocto.reporting import RunRecorder, aggregate_runs
from openocto.provenance import content_fingerprints


class RunControl:
    """Thread-safe pause/cancel flags checked before every physics step and call."""

    def __init__(self):
        self.cancelled = threading.Event()
        self.paused = threading.Event()
        self.bridge = ExternalDecisionBridge(self.checkpoint)

    def submit_action(self, payload: dict) -> dict:
        return self.bridge.submit_action(payload)

    def bridge_observation(self) -> dict | None:
        return self.bridge.snapshot()

    def checkpoint(self) -> None:
        while self.paused.is_set():
            if self.cancelled.wait(0.05):
                raise KeyboardInterrupt("operator_cancelled")
        if self.cancelled.is_set():
            raise KeyboardInterrupt("operator_cancelled")

    def cancel(self) -> None:
        self.cancelled.set()
        self.paused.clear()
        self.bridge.close()


class ArtifactSink(NullSink):
    """Record actual transitions and expose thread-safe UI callbacks."""

    def __init__(self, recorder, on_event, on_frame, started, on_rgbd=None):
        self.on_rgbd = on_rgbd
        self.current_frame = None
        self.recorder, self.on_event, self.on_frame, self.started = recorder, on_event, on_frame, started
        self.record = None
        self.last_frame_time = -1.0

    def capture(self, observation):
        if "rgb" not in observation.images:
            return
        stamp = float(observation.image_times.get("rgb", observation.state_time))
        if stamp <= self.last_frame_time:
            return
        self.last_frame_time = stamp
        rgb = observation.images["rgb"]
        self.recorder.frame(rgb, stamp)
        self.recorder.event("observation", {"simulated_seconds": stamp, **public_observation(observation)})
        if self.on_rgbd and self.current_frame:
            self.on_rgbd(self.current_frame(), stamp)
        elif self.on_frame:
            self.on_frame(rgb, stamp)

    def log_step(self, t, observation, action, result):
        self.capture(observation)
        self.capture(result.observation)
        self.recorder.event("control_step", {
            "step": t + 1, "simulated_seconds": result.observation.state_time,
            "state_time_before": observation.state_time, "robot_before": public_observation(observation)["robot"],
            "action": np.asarray(action.data).tolist(), "operation": action.meta.get("operation"),
            "skill_end": action.meta.get("skill_end", False),
        })
        if self.on_event and ("rgb" in result.observation.images or action.meta.get("skill_end")):
            self.on_event("progress", {"state": "running", "control_steps": t + 1, "simulated_seconds": result.observation.state_time, "wall_seconds": time.monotonic() - self.started, "feedback": result.observation.extra.get("feedback", {})})

    def on_trial_end(self, record):
        self.record = record

    def log_policy_messages(self, t, messages):
        self.recorder.event("policy_transcript_delta", {"control_step": t, "messages": redact(messages)})


def versions() -> dict:
    names = ("openocto", "inspect-robots", "inspect-robots-agent", "mujoco", "mink", "numpy", "httpx")
    result = {}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result


def _finalizing_rerun_sink(path: Path):
    """Own the upstream sink's file lifetime, not only its event flush.

    Inspect Robots 0.60 stops its worker and flushes at eval end, but leaves the
    SDK's global recording/FileSink open. Rerun 0.40 writes its final footer on
    disconnect; hashing before that makes an otherwise valid manifest stale.
    Only public SDK methods and the pinned upstream lifecycle hook are used.
    """
    import rerun as rr
    from inspect_robots.logging.rerun_sink import RerunSink

    class FinalizingRerunSink(RerunSink):
        def __init__(self):
            super().__init__(recording_path=str(path), spawn=False)
            self.recording = None
            self.finalized = False

        def on_eval_start(self, spec):
            super().on_eval_start(spec)
            if self.resolved_recording_path is not None:
                self.recording = rr.get_global_data_recording()

        def finalize(self, log=None):
            if self.finalized:
                return
            # The pinned hook does not inspect `log`; it stops/drains the
            # worker. None covers failures before core produced an EvalLog.
            super().on_eval_end(log)
            recording = self.recording
            if recording is not None:
                recording.disconnect()
                # The SDK sink replacement travels through its pipeline;
                # wait for it before sealing hashes or dropping references.
                recording.flush(timeout_sec=self.flush_timeout)
                current = rr.get_global_data_recording()
                if current is not None and current.get_recording_id() == recording.get_recording_id():
                    rr.set_global_data_recording(None)
                self.recording = None
            self.finalized = True

        def on_eval_end(self, log):
            self.finalize(log)

    return FinalizingRerunSink()


def _decision_source(settings: Settings, scenario) -> str:
    """Select the implementation once, for both execution and its recorded provenance."""
    if settings.mode == "assistant":
        return "codex-session/external"
    if settings.mode == "engineering":
        return "scripted-engineering"
    provider = resolve_provider(settings.provider, settings.model, settings.api_base_url)
    if provider == "openai":
        if (settings.multiview or settings.max_usd_budget is not None
                or any(c.operation == "push" for c in scenario.capabilities)):
            return "openai-chat-api"
        return "openai-responses-api"
    return f"{provider}-api"


def preflight(settings: Settings) -> str | None:
    if settings.mode in {"engineering", "assistant"}:
        return None
    provider = resolve_provider(settings.provider, settings.model, settings.api_base_url)
    try:
        endpoint = validated_endpoint(provider, settings.api_base_url or (settings.model if provider == "vla-http" else None))
    except ConfigError:
        return "vla_endpoint_missing" if provider == "vla-http" else "invalid_provider_endpoint"
    if provider == "vla-http":
        if not is_loopback_url(endpoint):
            if settings.max_usd_budget is not None:
                return "usd_budget_pricing_unknown"
            if not settings.allow_paid_api:
                return "paid_api_not_authorized"
        return None
    is_local_compat = provider == "openai-compat" and is_loopback_url(endpoint)
    if (settings.max_usd_budget is not None and lookup_pricing(settings.model)[1] is None
            and (settings.input_price_per_million is None or settings.output_price_per_million is None)):
        return "usd_budget_pricing_unknown"
    if not settings.allow_paid_api and not is_local_compat:
        return "paid_api_not_authorized"
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            return "openai_api_key_missing"
        model = settings.model.removeprefix("openai/")
        key = os.environ.get("OPENAI_API_KEY", "")
        if not re.fullmatch(r"gpt-[A-Za-z0-9._-]+", model) or (key and key in model):
            return "official_gpt_model_required"
        return None
    if not is_local_compat and not provider_api_key(provider, getattr(settings, "api_key_env", None), endpoint=endpoint):
        return f"{provider}_api_key_missing"
    return None


def run_episode(settings: Settings, *, control: RunControl | None = None, on_event: Callable | None = None, on_frame: Callable | None = None, on_rgbd: Callable | None = None) -> dict:
    """Run one real Inspect Robots trial, or record a truthful preflight blocker."""
    control = control or RunControl()
    started = time.monotonic()
    scenario = get_scenario(settings.scenario_id)
    scenario_metadata = {
        "scenario_id": scenario.id, "scenario_revision": scenario.revision,
        "scoring_version": scenario.scoring_version,
        "benchmark_protocol": scenario.protocol(settings),
    }
    package_versions = versions()
    provenance = content_fingerprints(scenario)
    blocker = preflight(settings)
    config = settings.public_dict()
    if blocker in {"invalid_provider_endpoint", "vla_endpoint_missing"}:
        # A rejected URL may contain userinfo or a query-string credential.
        config["api_base_url"] = "[REDACTED]"
        if blocker == "vla_endpoint_missing":
            config["model"] = "[REDACTED]"
            config["label"] = "[REDACTED]"
    config["provenance"] = provenance
    config["versions"] = package_versions
    config.update(scenario_metadata)
    config["scene_revision"] = scenario.revision
    config["scenario"] = scenario.public_dict()
    if settings.mode == "assistant":
        config["model"] = "codex-session/external"
        config["reasoning_effort"] = None
    scoring_mode = "sandbox" if settings.mode == "assistant" and settings.instruction != scenario.instruction else settings.mode
    recorder = RunRecorder(settings.output_dir, config)
    resolved_provider = (
        resolve_provider(getattr(settings, "provider", "auto"), settings.model, getattr(settings, "api_base_url", None))
        if settings.mode not in {"engineering", "assistant"}
        else None
    )
    decision_source = _decision_source(settings, scenario)
    metrics = {
        **scenario_metadata,
        "mode": settings.mode, "seed": settings.seed, "backend": scenario.backend, "backend_version": package_versions.get(scenario.backend, "not_recorded"),
        "robot": scenario.robot, "provider": resolved_provider,
        "requested_perturbation_profile": settings.perturbation_profile,
        "perturbation_profile": settings.perturbation_profile, "applied_perturbation_profile": None,
        "model": "codex-session/external" if settings.mode == "assistant" else (redact(config["model"]) if settings.mode != "engineering" else None),
        "live_model": False, "control_steps": 0, "model_calls": 0, "http_requests": 0, "successful_model_responses": 0,
        "manipulation_attempts": 0, "recovery_actions": 0, "simulated_seconds": 0.0,
        "wall_seconds": 0.0, "gpt_inference_seconds": 0.0, "inference_seconds": 0.0, "token_usage": None, "api_cost_usd": None,
        "estimated_cost_usd": None, "pricing_table_version": None, "grounding_stats": None,
        "status": "technical_abort", "success": None, "termination_reason": "not_started",
        "physics_timestep_seconds": settings.physics_dt,
        "control_step_budget": settings.control_step_budget,
        "max_model_calls": settings.max_model_calls,
        "max_output_tokens": settings.max_output_tokens,
        "reasoning_effort": settings.reasoning_effort,
        "task_instruction": redact(settings.instruction),
        "initialization_physics_steps": 0,
        "benchmark_eligible": settings.mode == "benchmark" and decision_source == "openai-responses-api",
        "provenance": provenance,
        "scoring_mode": scoring_mode,
        "decision_source": decision_source,
        "external_decisions": 0,
        "external_waiting_seconds": 0.0,
        "external_operator_model": redact(settings.external_operator_model) if settings.mode == "assistant" else None,
        "external_operator_provenance": "launch configuration; external session, no API response attestation" if settings.mode == "assistant" else None,
        "physics_fingerprint": None, "physics_configuration_unchanged": None,
        "physics_fingerprint_final_sha256": None,
    }
    if settings.mode == "assistant":
        metrics.update(reasoning_effort=None, api_cost_usd=0.0)

    def emit(kind: str, payload: dict) -> None:
        safe = redact(payload)
        recorder.event(kind, safe)
        if on_event:
            on_event(kind, safe)

    if blocker:
        metrics.update(status="blocked", termination_reason=blocker, wall_seconds=time.monotonic() - started)
        emit("blocked", {"reason": blocker, "message": "No model calls or simulator trial were executed"})
        paths = recorder.finish(metrics)
        return {**metrics, **paths}

    embodiment = policy = None
    rerun_sink = None
    terminal_override = None
    sink = ArtifactSink(recorder, on_event, on_frame, started, on_rgbd)
    inspect_sink = JsonLogSink(str(recorder.path / "inspect"))

    def verify_physics_configuration():
        final = scenario.capture_physics_fingerprint(embodiment)
        metrics["physics_fingerprint_final_sha256"] = final["sha256"]
        unchanged = final == metrics["physics_fingerprint"]
        metrics["physics_configuration_unchanged"] = unchanged
        if not unchanged:
            raise ValueError("Physical scenario configuration changed during execution")

    try:
        control.checkpoint()
        embodiment = scenario.create_embodiment(settings, checkpoint=control.checkpoint, on_capture=sink.capture)
        sink.current_frame = embodiment.current_frame
        applied = getattr(getattr(embodiment, "world", None), "perturbation_profile", "nominal")
        metrics["applied_perturbation_profile"] = applied
        if applied != settings.perturbation_profile:
            raise ValueError("Requested perturbation was not applied by the scenario")
        metrics["physics_fingerprint"] = scenario.capture_physics_fingerprint(embodiment)
        recorder.record_physics_fingerprint(metrics["physics_fingerprint"])
        if settings.mode == "engineering":
            policy = scenario.create_engineering_policy(embodiment.current_frame, embodiment.plan, emit)
        elif settings.mode == "assistant":
            policy = ExternalPolicy(settings, frame=embodiment.current_frame, plan=embodiment.plan, bridge=control.bridge, emit=emit, capabilities=scenario.capabilities, policy_guidance=scenario.policy_guidance, scenario_revision=scenario.revision)
        elif resolved_provider == "vla-http":
            from openocto.agents.vla import VLAHttpPolicy
            policy = VLAHttpPolicy(settings, frame=embodiment.current_frame, plan=embodiment.plan, checkpoint=control.checkpoint, emit=emit, capabilities=scenario.capabilities)
        elif decision_source == "openai-responses-api":
            policy = VisualPolicy(settings, frame=embodiment.current_frame, plan=embodiment.plan, checkpoint=control.checkpoint, emit=emit, capabilities=scenario.capabilities, policy_guidance=scenario.policy_guidance)
        else:
            from openocto.agents.providers import UniversalVisualPolicy
            policy = UniversalVisualPolicy(settings, frame=embodiment.current_frame, plan=embodiment.plan, checkpoint=control.checkpoint, emit=emit, capabilities=scenario.capabilities, policy_guidance=scenario.policy_guidance)
        scene = Scene(id=f"{scenario.id}-seed-{settings.seed}", instruction=redact(settings.instruction), init_seed=settings.seed, target=Target(scenario.id) if scoring_mode != "sandbox" else None)
        # Inspect's score metadata reserves "benchmark" for official Responses.
        # The task verdict still uses the scenario's unchanged physical evaluator.
        scorer_mode = ("provider_benchmark" if scoring_mode == "benchmark" and not metrics["benchmark_eligible"]
                       else scoring_mode)
        task = Task(name=scenario.name + " / " + settings.mode, scenes=[scene], scorer=scenario.create_scorer(scorer_mode), max_steps=settings.control_step_budget, metadata={**scenario_metadata, "backend": scenario.backend, "mode": settings.mode, "layout_seed_convention": "scene.init_seed is exact layout seed; Inspect separately records derived rollout seed"})

        def before_scoring(record, scene):
            # Read-only. No hidden unbudgeted settling or object movement.
            verify_physics_configuration()
            record.metadata.update(scenario_metadata, decision_source=decision_source,
                                   benchmark_eligible=metrics["benchmark_eligible"])
            record.metadata["physics_fingerprint_sha256"] = metrics["physics_fingerprint"]["sha256"]
            record.metadata["privileged_evaluation"] = scenario.evaluate(embodiment)
            record.metadata["layout_seed"] = settings.seed

        sinks = [inspect_sink, sink]
        if importlib.util.find_spec("rerun") is not None:
            rerun_sink = _finalizing_rerun_sink(recorder.path / "replay.rrd")
            sinks.append(rerun_sink)
        emit("status", {"state": "running", "mode": settings.mode, "seed": settings.seed, "backend": scenario.backend, "scenario_id": scenario.id})
        inspect_eval(task, policy, embodiment, log_dir=str(recorder.path / "inspect"), sinks=sinks, approver=ClampApprover(embodiment.info.action_space), store_frames=True, store_actions=True, seed=0, fail_on_error=True, before_scoring=before_scoring)
    except KeyboardInterrupt:
        terminal_override = "cancelled"
        metrics.update(status="cancelled", termination_reason="operator_cancelled")
    except Exception as exc:
        terminal_override = "technical_abort"
        metrics.update(status="technical_abort", termination_reason=f"infrastructure_error:{type(exc).__name__}")
        emit("technical_abort", {"category": type(exc).__name__, "message": redact(str(exc))})
    finally:
        record = sink.record
        if record is not None:
            status, success, reason = classify_outcome(record, scoring_mode)
            if terminal_override is None:
                metrics.update(status=status, success=success, termination_reason=redact(reason))
            metrics["inspect_derived_seed"] = record.seed
            recorder.event("trial_record", {"status": record.status, "termination_reason": redact(record.termination_reason), "error": redact(record.error), "metadata": redact(record.metadata), "policy_transcript": redact(record.policy_transcript)})
        if embodiment is not None:
            metrics["control_steps"] = embodiment.steps
            metrics["initialization_physics_steps"] = embodiment.initialization_steps
            metrics["simulated_seconds"] = embodiment.steps * settings.physics_dt
            # Evaluator snapshots are artifact-only, never tool feedback.
            try:
                metrics["privileged_evaluation"] = scenario.evaluate(embodiment)
            except Exception as exc:
                metrics.update(status="technical_abort", success=None, termination_reason=f"evaluator_error:{type(exc).__name__}")
        if policy is not None:
            metrics.update(model_calls=getattr(policy, "calls", 0), manipulation_attempts=getattr(policy, "attempts", 0), recovery_actions=getattr(policy, "recovery_actions", 0), gpt_inference_seconds=getattr(policy, "inference_seconds", 0.0))
            metrics["inference_seconds"] = getattr(policy, "inference_seconds", 0.0)
            metrics["external_decisions"] = getattr(policy, "external_decisions", 0)
            metrics["external_waiting_seconds"] = getattr(policy, "external_waiting_seconds", 0.0)
            transport = getattr(policy, "transport", None)
            if transport:
                from openocto.agents.pricing import estimate_cost_usd
                usage = dict(transport.usage) or None
                est = estimate_cost_usd(settings.model, usage) if usage else {}
                metrics.update(
                    model_calls=transport.calls,
                    http_requests=transport.calls,
                    token_usage=usage,
                    estimated_cost_usd=est.get("estimated_cost_usd"),
                    pricing_table_version=est.get("pricing_table_version"),
                )
            elif hasattr(policy, "cost_summary"):
                summary = policy.cost_summary()
                client_calls = getattr(getattr(policy, "client", None), "calls", getattr(policy, "calls", 0))
                metrics.update(
                    model_calls=client_calls,
                    http_requests=client_calls,
                    token_usage=summary.get("token_usage"),
                    api_cost_usd=summary.get("api_cost_usd"),
                    estimated_cost_usd=summary.get("estimated_cost_usd"),
                    pricing_table_version=summary.get("pricing_table_version"),
                    grounding_stats=summary.get("grounding_stats"),
                    budget_spent_usd=summary.get("budget_spent_usd"),
                    cost_unverified=summary.get("cost_unverified", False),
                )
                if summary.get("budget_halted") and metrics.get("status") == "technical_abort":
                    metrics["termination_reason"] = summary["budget_halted"]
            elif resolved_provider == "vla-http":
                metrics.update(http_requests=policy.calls, estimated_cost_usd=0.0 if is_loopback_url(policy.endpoint) else None)
            metrics["successful_model_responses"] = getattr(policy, "successful_responses", 0)
            metrics["live_model"] = settings.mode != "engineering" and metrics["successful_model_responses"] > 0
            try:
                policy.close()
            except Exception as exc:
                metrics.update(status="technical_abort", success=None, termination_reason=f"policy_cleanup_error:{type(exc).__name__}")
        if embodiment is not None:
            if metrics["physics_fingerprint"] is not None:
                try:
                    verify_physics_configuration()
                except Exception as exc:
                    metrics.update(status="technical_abort", success=None,
                                   physics_configuration_unchanged=False,
                                   termination_reason=f"physics_configuration_error:{type(exc).__name__}")
            try:
                embodiment.close()
            except Exception as exc:
                metrics.update(status="technical_abort", success=None, termination_reason=f"simulator_cleanup_error:{type(exc).__name__}")
        if rerun_sink is not None:
            # Also close on core exception/cancellation paths. If this fails,
            # retain partial artifacts but do not seal a knowingly mutable file.
            try:
                rerun_sink.finalize()
            except Exception as exc:
                emit("artifact_finalization_error", {"artifact": "replay.rrd", "category": type(exc).__name__})
                raise RuntimeError("Rerun recording could not be closed; artifact manifest was not sealed") from exc
            metrics["rerun_finalized"] = bool(rerun_sink.finalized and rerun_sink.resolved_recording_path is not None)
        metrics["wall_seconds"] = time.monotonic() - started
        if inspect_sink.path:
            metrics["inspect_log"] = str(inspect_sink.path)
        emit("completed", metrics)
        paths = recorder.finish(metrics)
    return {**metrics, **paths}


def run_benchmark(settings: Settings, *, control: RunControl | None = None, on_event=None, on_frame=None, on_rgbd=None) -> dict:
    """Run the selected scenario's frozen seed protocol through Inspect Robots."""
    control = control or RunControl()
    scenario = get_scenario(settings.scenario_id)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(settings.output_dir) / f"benchmark-{stamp}"
    runs = []
    budget = BudgetGuard(settings.max_usd_budget)
    batch_settings = settings.model_copy(update={"mode": "benchmark", "instruction": scenario.instruction})
    provider_batch = _decision_source(batch_settings, scenario) != "openai-responses-api"
    for index, seed in enumerate(scenario.benchmark_seeds):
        if control.cancelled.is_set():
            break
        config = Settings.model_validate({
            **settings.public_dict(), "mode": "benchmark", "seed": seed, "instruction": scenario.instruction,
            "output_dir": str(output / "trials"), "max_usd_budget": budget.remaining(),
        })
        if on_event:
            on_event("benchmark_progress", {"trial_index": index + 1, "trial_count": len(scenario.benchmark_seeds), "seed": seed, "scenario_id": scenario.id})
        callbacks = {"on_rgbd": on_rgbd} if on_rgbd is not None else {}
        result = run_episode(config, control=control, on_event=on_event, on_frame=on_frame, **callbacks)
        runs.append(result["run_dir"])
        budget.reconcile(result)
        if settings.max_usd_budget is not None and (
            budget.unmetered or not budget.remaining() or "usd_budget_" in str(result.get("termination_reason"))
        ):
            break
        # An unsafe physical fault must not silently advance to another scene.
        if result["status"] == "safety_abort" or (result["status"] == "technical_abort" and "EmbodimentFault" in result.get("termination_reason", "")):
            break
    options = {"provider_batch": True} if provider_batch else {}
    aggregate = aggregate_runs(runs, output, protocol=scenario.protocol(settings), **options)
    return {**aggregate, "run_dir": str(output.resolve()), "report": str((output / "aggregate.html").resolve()), "result": str((output / "aggregate.json").resolve())}
