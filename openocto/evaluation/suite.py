"""Parallel matrix benchmark suite runner with checkpoint/resume, dry-run costing, and USD caps."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable

from openocto.agents.pricing import BudgetGuard, accounted_cost, estimate_trial_cost
from openocto.analytics.leaderboard import export_leaderboard
from openocto.config import Settings
from openocto.evaluation.runner import RunControl, run_episode
from openocto.reporting.recorder import verify_run
from openocto.reporting.outcomes import validate_outcome
from openocto.scenarios import get_scenario
from openocto.scenarios.suites import get_suite, scenario_taxonomy


@dataclass(frozen=True)
class ModelSpec:
    model: str
    provider: str = "auto"
    mode: str = "benchmark"  # "benchmark" or "engineering"
    api_base_url: str | None = None
    api_key_env: str | None = None
    reasoning_effort: str | None = "low"
    multiview: bool = False
    label: str = ""

    @property
    def slug(self) -> str:
        raw = self.label or ("engineering" if self.mode == "engineering" else f"{self.provider}-{self.model}")
        return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw)[:64]


@dataclass(frozen=True)
class TrialSlot:
    slot_id: str
    model_spec: ModelSpec
    scenario_id: str
    seed: int
    perturbation_profile: str


@dataclass
class SuiteConfig:
    suite_id: str = "openocto-quick-v1"
    models: tuple[ModelSpec, ...] = field(default_factory=lambda: (ModelSpec(model="engineering", mode="engineering"),))
    output_dir: Path = Path("runs/suites")
    workers: int = 2
    max_usd_budget: float | None = None
    allow_paid_api: bool = False
    render_width: int = 640
    render_height: int = 480
    seeds_override: int | None = None
    perturbation_override: tuple[str, ...] | None = None
    resume_dir: Path | None = None


def build_trial_matrix(config: SuiteConfig) -> list[TrialSlot]:
    suite = get_suite(config.suite_id)
    if config.seeds_override is not None and config.seeds_override <= 0:
        raise ValueError("seeds_override must be positive")
    if config.max_usd_budget is not None and not (0 < config.max_usd_budget <= 10000):
        raise ValueError("max_usd_budget must be positive and at most 10000")
    perturbations = config.perturbation_override or suite.perturbation_profiles
    slots: list[TrialSlot] = []
    for model_spec in config.models:
        if model_spec.mode not in {"benchmark", "engineering"}:
            raise ValueError("Suite trials require benchmark or engineering mode")
        for sid in suite.scenario_ids:
            spec = get_scenario(sid)
            max_seeds = config.seeds_override if config.seeds_override is not None else suite.seeds_per_scenario
            seeds = spec.benchmark_seeds[:max_seeds] if max_seeds is not None else spec.benchmark_seeds
            for pert in perturbations:
                spec.validate_perturbation(pert)
                for seed in seeds:
                    slot_id = f"{model_spec.slug}__{sid}__{pert}__s{seed}"
                    slots.append(TrialSlot(slot_id, model_spec, sid, int(seed), pert))
    if not slots or len({slot.slot_id for slot in slots}) != len(slots):
        raise ValueError("Suite requires unique nonempty trial slots; check model labels and perturbations")
    return slots


def _workers(config: SuiteConfig) -> int:
    # A paid trial has exclusive use of the remaining allowance until reconciled.
    return 1 if config.max_usd_budget is not None else max(1, config.workers)


def estimate_suite(config: SuiteConfig) -> dict[str, Any]:
    """Dry-run preflight planner: trial matrix, estimated tokens, wall time, and USD cost."""
    slots = build_trial_matrix(config)
    by_model: dict[str, dict[str, Any]] = {}
    total_usd = 0.0
    any_unknown = False

    for slot in slots:
        key = slot.model_spec.slug
        entry = by_model.setdefault(
            key,
            {
                "slug": key,
                "model": slot.model_spec.model,
                "provider": slot.model_spec.provider,
                "mode": slot.model_spec.mode,
                "trials": 0,
                "estimated_input_tokens": 0,
                "estimated_output_tokens": 0,
                "estimated_usd": 0.0,
                "pricing_known": True,
            },
        )
        entry["trials"] += 1
        if slot.model_spec.mode == "engineering":
            continue
        tax = scenario_taxonomy(slot.scenario_id)
        est = estimate_trial_cost(slot.model_spec.model, expected_turns=tax["expected_turns"])
        entry["estimated_input_tokens"] += est["estimated_input_tokens"]
        entry["estimated_output_tokens"] += est["estimated_output_tokens"]
        if est.get("estimated_cost_usd") is None:
            entry["pricing_known"] = False
            entry["estimated_usd"] = None
            any_unknown = True
        else:
            entry["estimated_usd"] = round(entry["estimated_usd"] + float(est["estimated_cost_usd"]), 6)
            total_usd += float(est["estimated_cost_usd"])

    return {
        "suite_id": config.suite_id,
        "total_trials": len(slots),
        "workers": _workers(config),
        "max_usd_budget": config.max_usd_budget,
        "estimated_total_usd": None if any_unknown else round(total_usd, 6),
        "pricing_known": not any_unknown,
        "exceeds_budget": bool(config.max_usd_budget is not None and total_usd > config.max_usd_budget),
        "models": list(by_model.values()),
    }


def _matrix_digest(config: SuiteConfig, slots: list[TrialSlot]) -> str:
    """A resume can change workers, the cap or authorization, but not the experiment."""
    matrix = {
        "suite": config.suite_id, "width": config.render_width, "height": config.render_height,
        "slots": [asdict(slot) for slot in slots],
        "scenarios": {sid: get_scenario(sid).public_dict() for sid in {s.scenario_id for s in slots}},
    }
    return hashlib.sha256(json.dumps(matrix, sort_keys=True).encode()).hexdigest()


def _save_checkpoint(path: Path, meta: dict, attempts: list[dict], completed: dict, *, active=None) -> None:
    payload = {
        **meta, "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_count": len(completed), "completed_slots": completed,
        "attempts": attempts, "active_slot": active,
    }
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    staged.replace(path)


def _restore(path: Path, meta: dict, slots: list[TrialSlot]) -> tuple[list[dict], dict]:
    # Never reinterpret a missing, corrupt or incompatible checkpoint as an empty balance.
    if not path.is_file():
        raise ValueError("Cannot resume without suite_state.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("matrix_sha256") != meta["matrix_sha256"] or data.get("suite_id") != meta["suite_id"]:
        raise ValueError("Cannot resume a different or unidentified suite matrix")
    if data.get("active_slot"):
        raise ValueError("An interrupted paid trial has unreconciled spend; review its artifacts before resuming")
    attempts = data["attempts"]
    by_id = {s.slot_id: s for s in slots}
    completed = {}
    for info in attempts:
        slot = by_id.get(info["slot_id"])
        if slot is None:
            raise ValueError("Checkpoint contains an unrelated trial")
        rdir = Path(info["run_dir"]).resolve()
        if not rdir.is_relative_to(path.parent / "trials"):
            raise ValueError("Trial is outside the resumed suite")
        verify_run(rdir)
        result = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
        if (result.get("scenario_id") != slot.scenario_id or result.get("seed") != slot.seed
                or result.get("perturbation_profile") != slot.perturbation_profile
                or result.get("mode") != slot.model_spec.mode
                or (slot.model_spec.mode == "benchmark" and result.get("model") != slot.model_spec.model)):
            raise ValueError("Recorded trial does not match the resumed slot")
        info["estimated_cost_usd"] = accounted_cost(result)
        info["cost_unverified"] = bool(result.get("cost_unverified") or info["estimated_cost_usd"] is None)
        if validate_outcome(result)["scored"]:
            completed[slot.slot_id] = info
    return attempts, completed


def _run_slot_in_subprocess(settings_dict: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker isolating OpenGL/EGL contexts, Rerun global recording, and GIL."""
    from openocto.config import Settings as _Settings
    from openocto.evaluation.runner import run_episode as _run_episode

    settings = _Settings.model_validate(settings_dict)
    return _run_episode(settings)


def run_suite(
    config: SuiteConfig,
    *,
    control: RunControl | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute a resumable multi-model suite, serializing trials when a shared cap is set."""
    control = control or RunControl()
    started = time.monotonic()
    if config.resume_dir is not None:
        suite_dir = Path(config.resume_dir).resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        suite_dir = (Path(config.output_dir) / f"suite-{config.suite_id}-{stamp}").resolve()
    trials_root = suite_dir / "trials"
    state_path = suite_dir / "suite_state.json"
    if config.resume_dir is not None and config.max_usd_budget is None and state_path.is_file():
        # Omitting --max-usd on resume must never disable a previously set cap.
        previous = json.loads(state_path.read_text(encoding="utf-8"))
        config = replace(config, max_usd_budget=previous.get("max_usd_budget"))
    slots = build_trial_matrix(config)
    suite_meta = {
        "schema": "openocto-suite-v2",
        "suite_id": config.suite_id, "matrix_sha256": _matrix_digest(config, slots),
        "suite_dir": str(suite_dir), "total_slots": len(slots),
        "workers": _workers(config), "max_usd_budget": config.max_usd_budget,
    }
    attempts, completed_slots = _restore(state_path, suite_meta, slots) if config.resume_dir is not None else ([], {})
    trials_root.mkdir(parents=True, exist_ok=True)
    budget = BudgetGuard(config.max_usd_budget)
    for attempt in attempts:
        budget.reconcile(attempt)
    budget_halted = config.max_usd_budget is not None and (budget.unmetered or not budget.remaining())
    pending_slots = [s for s in slots if s.slot_id not in completed_slots]

    def _build_slot_settings(slot: TrialSlot, remaining_usd: float | None) -> Settings:
        return Settings(
            scenario_id=slot.scenario_id,
            provider=slot.model_spec.provider,
            model=slot.model_spec.model,
            api_base_url=slot.model_spec.api_base_url,
            api_key_env=slot.model_spec.api_key_env,
            reasoning_effort=slot.model_spec.reasoning_effort,
            mode=slot.model_spec.mode,
            seed=slot.seed,
            output_dir=trials_root / slot.model_spec.slug,
            render_width=config.render_width,
            render_height=config.render_height,
            perturbation_profile=slot.perturbation_profile,
            multiview=slot.model_spec.multiview,
            allow_paid_api=config.allow_paid_api,
            max_usd_budget=remaining_usd,
            label=slot.model_spec.label or slot.model_spec.slug,
        )

    def _record_result(slot: TrialSlot, result: dict[str, Any]) -> dict[str, Any]:
        nonlocal budget_halted
        cost = accounted_cost(result)
        slot_record = {
            "slot_id": slot.slot_id,
            "model_slug": slot.model_spec.slug,
            "model": slot.model_spec.model,
            "provider": slot.model_spec.provider,
            "mode": slot.model_spec.mode,
            "scenario_id": slot.scenario_id,
            "seed": slot.seed,
            "perturbation_profile": slot.perturbation_profile,
            "status": result.get("status"),
            "success": result.get("success"),
            "control_steps": result.get("control_steps"),
            "estimated_cost_usd": cost,
            "cost_unverified": bool(result.get("cost_unverified") or cost is None),
            "run_dir": result.get("run_dir"),
        }
        budget.reconcile(result)
        budget_halted = config.max_usd_budget is not None and (
            budget.unmetered or not budget.remaining() or "usd_budget_" in str(result.get("termination_reason"))
        )
        attempts.append(slot_record)
        if validate_outcome(result)["scored"]:
            completed_slots[slot.slot_id] = slot_record
        _save_checkpoint(state_path, suite_meta, attempts, completed_slots)
        if on_progress:
            on_progress(
                {
                    "suite_id": config.suite_id,
                    "completed": len(completed_slots),
                    "total": len(slots),
                    "spent_usd": round(budget.spent_usd, 8),
                    "latest": slot_record,
                }
            )
        return slot_record

    workers = min(_workers(config), len(pending_slots) or 1)
    _save_checkpoint(state_path, suite_meta, attempts, completed_slots)
    if workers == 1:
        for slot in pending_slots:
            if control.cancelled.is_set() or budget_halted:
                break
            settings = _build_slot_settings(slot, budget.remaining())
            if config.max_usd_budget is not None and slot.model_spec.mode == "benchmark":
                _save_checkpoint(state_path, suite_meta, attempts, completed_slots, active=slot.slot_id)
            result = run_episode(settings, control=control)
            _record_result(slot, result)
    else:
        # Only uncapped work is parallel. Limit the queue and drain every started
        # future on cancellation so costs and completed trials are never dropped.
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pending = iter(pending_slots)
            active = {}
            while True:
                while len(active) < workers and not control.cancelled.is_set():
                    slot = next(pending, None)
                    if slot is None:
                        break
                    payload = _build_slot_settings(slot, None).model_dump(mode="json")
                    active[pool.submit(_run_slot_in_subprocess, payload)] = slot
                if not active:
                    break
                if control.cancelled.is_set():
                    for future in active:
                        future.cancel()
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    slot = active.pop(future)
                    if not future.cancelled():
                        _record_result(slot, future.result())

    _save_checkpoint(state_path, suite_meta, attempts, completed_slots)
    exported = export_leaderboard(trials_root, suite_dir / "leaderboard", include_engineering=True, include_assistant=True)
    summary = {
        **suite_meta,
        "wall_seconds": round(time.monotonic() - started, 3),
        "completed_slots": len(completed_slots),
        "attempted_slots": len(attempts),
        "cost_unverified": budget.unmetered,
        "budget_halted": budget_halted,
        "cancelled": control.cancelled.is_set(),
        "spent_estimated_usd": round(budget.spent_usd, 8),
        "leaderboard_json": exported["json_path"],
        "leaderboard_html": exported["html_path"],
        "badge_svg": exported["badge_path"],
        "leaderboard": exported["leaderboard"],
    }
    (suite_dir / "suite_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
