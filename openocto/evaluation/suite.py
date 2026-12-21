"""Parallel matrix benchmark suite runner with checkpoint/resume, dry-run costing, and USD caps."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

from openocto.agents.pricing import estimate_trial_cost
from openocto.analytics.leaderboard import export_leaderboard
from openocto.config import Settings
from openocto.evaluation.runner import RunControl, run_episode
from openocto.reporting.recorder import verify_run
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
    perturbations = config.perturbation_override or suite.perturbation_profiles
    slots: list[TrialSlot] = []
    for model_spec in config.models:
        for sid in suite.scenario_ids:
            spec = get_scenario(sid)
            max_seeds = config.seeds_override if config.seeds_override is not None else suite.seeds_per_scenario
            seeds = spec.benchmark_seeds[:max_seeds] if max_seeds is not None else spec.benchmark_seeds
            for pert in perturbations:
                for seed in seeds:
                    slot_id = f"{model_spec.slug}__{sid}__{pert}__s{seed}"
                    slots.append(TrialSlot(slot_id, model_spec, sid, int(seed), pert))
    return slots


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
            any_unknown = True
        else:
            entry["estimated_usd"] = round(entry["estimated_usd"] + float(est["estimated_cost_usd"]), 6)
            total_usd += float(est["estimated_cost_usd"])

    return {
        "suite_id": config.suite_id,
        "total_trials": len(slots),
        "workers": max(1, config.workers),
        "max_usd_budget": config.max_usd_budget,
        "estimated_total_usd": None if (any_unknown and total_usd == 0.0) else round(total_usd, 6),
        "exceeds_budget": bool(config.max_usd_budget is not None and total_usd > config.max_usd_budget),
        "models": list(by_model.values()),
    }


def _load_checkpoint(state_path: Path) -> dict[str, dict[str, Any]]:
    if not state_path.is_file():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data.get("completed_slots") or {}
    except (OSError, ValueError):
        return {}


def _save_checkpoint(state_path: Path, suite_meta: dict[str, Any], completed_slots: dict[str, dict[str, Any]]) -> None:
    payload = {
        **suite_meta,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_count": len(completed_slots),
        "completed_slots": completed_slots,
    }
    state_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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
    """Execute a resumable, parallel multi-model benchmark suite with hard USD budget enforcement."""
    control = control or RunControl()
    started = time.monotonic()
    slots = build_trial_matrix(config)

    if config.resume_dir is not None:
        suite_dir = Path(config.resume_dir).resolve()
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        suite_dir = (Path(config.output_dir) / f"suite-{config.suite_id}-{stamp}").resolve()
    trials_root = suite_dir / "trials"
    trials_root.mkdir(parents=True, exist_ok=True)
    state_path = suite_dir / "suite_state.json"

    completed_slots = _load_checkpoint(state_path)
    # Verify previously completed slots before skipping them
    valid_completed: dict[str, dict[str, Any]] = {}
    for slot_id, info in completed_slots.items():
        rdir = info.get("run_dir")
        if rdir and Path(rdir).is_dir():
            try:
                verify_run(rdir)
                valid_completed[slot_id] = info
            except Exception:
                pass
    completed_slots = valid_completed

    suite_meta = {
        "schema": "openocto-suite-v1",
        "suite_id": config.suite_id,
        "suite_dir": str(suite_dir),
        "total_slots": len(slots),
        "workers": max(1, config.workers),
        "max_usd_budget": config.max_usd_budget,
    }

    lock = threading.Lock()
    spent_usd = sum(float(v.get("estimated_cost_usd") or 0.0) for v in completed_slots.values())
    budget_halted = threading.Event()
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
            max_usd_budget=remaining_usd if (remaining_usd and remaining_usd > 0) else None,
            label=slot.model_spec.label or slot.model_spec.slug,
        )

    def _record_result(slot: TrialSlot, result: dict[str, Any]) -> dict[str, Any]:
        nonlocal spent_usd
        cost = float(result.get("api_cost_usd") or result.get("estimated_cost_usd") or 0.0)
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
            "run_dir": result.get("run_dir"),
        }
        with lock:
            spent_usd += cost
            if config.max_usd_budget is not None and spent_usd >= config.max_usd_budget:
                budget_halted.set()
            completed_slots[slot.slot_id] = slot_record
            _save_checkpoint(state_path, suite_meta, completed_slots)
            done = len(completed_slots)
        if on_progress:
            on_progress(
                {
                    "suite_id": config.suite_id,
                    "completed": done,
                    "total": len(slots),
                    "spent_usd": round(spent_usd, 6),
                    "latest": slot_record,
                }
            )
        return slot_record

    workers = max(1, min(config.workers, len(pending_slots) or 1))
    if workers == 1:
        for slot in pending_slots:
            if control.cancelled.is_set() or budget_halted.is_set():
                break
            remaining = max(0.0, config.max_usd_budget - spent_usd) if config.max_usd_budget is not None else None
            if remaining is not None and remaining <= 0.0 and slot.model_spec.mode != "engineering":
                budget_halted.set()
                break
            result = run_episode(_build_slot_settings(slot, remaining), control=control)
            _record_result(slot, result)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_map = {}
            for slot in pending_slots:
                if control.cancelled.is_set() or budget_halted.is_set():
                    break
                remaining = max(0.0, config.max_usd_budget - spent_usd) if config.max_usd_budget is not None else None
                settings_dict = _build_slot_settings(slot, remaining).model_dump(mode="json")
                future_map[pool.submit(_run_slot_in_subprocess, settings_dict)] = slot
            for fut in as_completed(future_map):
                slot = future_map[fut]
                result = fut.result()
                _record_result(slot, result)
                if control.cancelled.is_set() or budget_halted.is_set():
                    for pending_fut in future_map:
                        pending_fut.cancel()
                    break

    _save_checkpoint(state_path, suite_meta, completed_slots)
    exported = export_leaderboard(trials_root, suite_dir / "leaderboard", include_engineering=True, include_assistant=True)
    summary = {
        **suite_meta,
        "wall_seconds": round(time.monotonic() - started, 3),
        "completed_slots": len(completed_slots),
        "budget_halted": budget_halted.is_set(),
        "cancelled": control.cancelled.is_set(),
        "spent_estimated_usd": round(spent_usd, 6),
        "leaderboard_json": exported["json_path"],
        "leaderboard_html": exported["html_path"],
        "badge_svg": exported["badge_path"],
        "leaderboard": exported["leaderboard"],
    }
    (suite_dir / "suite_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
