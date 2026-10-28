"""Record real common-runner engineering trials, keeping every outcome and artifact.

No model API calls, automatic retries, or cross-scenario success pooling occur.
The output directory must be new; historical evidence is never overwritten.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from openocto.config import Settings
from openocto.evaluation.runner import run_episode
from openocto.reporting import verify_run
from openocto.reporting.protocol import batch_protocol, physics_compatibility
from openocto.scenarios import get_scenario, list_scenarios


def write_new(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, indent=2) + "\n")


def engineering_compatibility(records: list[dict]) -> dict:
    """Read-only gate for finalized result.json records, including viewer state.

    Missing historical viewer settings stay unknown; they are not inferred as
    False or pooled with either explicitly recorded viewer setting.
    """
    _, issues, homogeneous_protocol = batch_protocol(records)
    physics = physics_compatibility(records)
    issues.extend(physics["physics_validation_issues"])
    keys = (
        "mode", "backend", "backend_version", "robot", "model", "decision_source",
        "scenario_id", "scenario_revision", "scoring_version", "benchmark_protocol",
        "scene_revision", "instruction", "task_instruction", "physics_dt",
        "physics_timestep_seconds", "control_step_budget", "viewer", "render_width", "render_height",
    )
    signatures = {
        json.dumps({**{key: record.get(key) for key in keys},
                    "asset_sha256": (record.get("provenance") or {}).get("asset_sha256"),
                    "evaluator_version": (record.get("privileged_evaluation") or {}).get("scoring_version")},
                   sort_keys=True, separators=(",", ":"))
        for record in records
    }
    if not records:
        issues.append("No finalized engineering records were supplied")
    if any(record.get("mode") != "engineering" for record in records):
        issues.append("Only engineering records may contribute to the engineering summary")
    if len(signatures) > 1:
        issues.append("Recorded engineering configuration (including viewer) differs; successes cannot be pooled")
    compatible = bool(records) and homogeneous_protocol and len(signatures) == 1 and not issues
    return {
        **physics,
        "schema": "openocto-engineering-compatibility-v1",
        "recorded_trials": len(records), "homogeneous_configuration": compatible,
        "homogeneous_scenario_protocol": homogeneous_protocol,
        "recorded_viewer_settings": [json.loads(value) for value in sorted({json.dumps(record.get("viewer")) for record in records})],
        "successes": sum(record.get("success") is True for record in records) if compatible else None,
        "validation_issues": issues,
    }


def verify_recording(run_dir: Path) -> dict:
    executable = shutil.which("rerun")
    sibling = Path(sys.executable).with_name("rerun")
    if executable is None and sibling.is_file():
        executable = str(sibling)
    if executable is None:
        return {"available": False, "valid": False, "reason": "rerun_cli_unavailable"}
    if not (run_dir / "replay.rrd").is_file():
        return {"available": True, "valid": False, "reason": "recording_missing"}
    try:
        process = subprocess.run(
            [executable, "rrd", "verify", str(run_dir / "replay.rrd")],
            text=True, capture_output=True, timeout=120, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": True, "valid": False, "reason": f"{type(exc).__name__}: {exc}"}
    return {
        "available": True, "valid": process.returncode == 0,
        "exit_code": process.returncode, "output": (process.stdout + process.stderr).strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=[spec.id for spec in list_scenarios()])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scenario = get_scenario(args.scenario)
    seeds = list(args.seeds if args.seeds is not None else scenario.benchmark_seeds)
    if len(set(seeds)) != len(seeds):
        parser.error("Seeds must be unique; every requested outcome is retained")
    if args.output.exists():
        parser.error("Output already exists; select a new directory to preserve prior evidence")
    settings = [Settings(
        scenario_id=scenario.id, mode="engineering", seed=seed,
        output_dir=args.output / "trials", allow_paid_api=False,
        label="V0.2 physical validation: scripted engineering, not model autonomy",
    ) for seed in seeds]
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("RERUN_ANALYTICS_ENABLED", "false")
    rows = []
    for config in settings:
        before = set((args.output / "trials").glob("*"))
        try:
            result = run_episode(config)
            run_dir = Path(result["run_dir"])
            try:
                integrity = verify_run(run_dir)
            except (ValueError, OSError, KeyError) as exc:
                integrity = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
            row = {"seed": config.seed, "result": result, "integrity": integrity}
        except Exception as exc:
            # An infrastructure exception is retained as an unverified attempt;
            # the script neither retries nor fabricates a completed trial result.
            row = {
                "seed": config.seed, "error": f"{type(exc).__name__}: {exc}",
                "partial_artifact_directories": sorted(str(p) for p in set((args.output / "trials").glob("*")) - before),
                "integrity": {"valid": False},
            }
        rows.append(row)
        write_new(args.output / f"seed-{config.seed}.json", row)
        actual = row.get("result", {})
        print(json.dumps({
            "scenario_id": scenario.id, "seed": config.seed,
            "status": actual.get("status", "unverified_infrastructure_exception"),
            "success": actual.get("success"), "control_steps": actual.get("control_steps"),
            "simulated_seconds": actual.get("simulated_seconds"),
            "integrity_valid": row["integrity"]["valid"], "run_dir": actual.get("run_dir"),
            "error": row.get("error"),
        }), flush=True)
    # Validate after all runs have finalized, also guarding against a later run
    # unexpectedly changing an earlier recording through a shared SDK lifetime.
    recorded_results = []
    for row in rows:
        result = row.get("result")
        if result is None:
            continue
        path = Path(result["run_dir"])
        try:
            row["integrity_after_batch"] = verify_run(path)
            recorded_results.append(json.loads((path / "result.json").read_text(encoding="utf-8")))
        except (ValueError, OSError, KeyError) as exc:
            row["integrity_after_batch"] = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
        row["rerun_verification"] = verify_recording(path)
    compatibility = engineering_compatibility(recorded_results)
    summary = {
        "schema": "openocto-physical-validation-v0.2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "classification": "scripted_engineering_NOT_MODEL_AUTONOMY",
        "official_api_benchmark": False, "model_api_calls": 0,
        "scenario": scenario.public_dict(), "requested_seeds": seeds,
        "attempts": len(rows), "completed_runs": sum("result" in row for row in rows),
        "successes": compatibility["successes"],
        "compatibility": compatibility,
        "all_artifacts_valid": all(row.get("integrity_after_batch", {}).get("valid") for row in rows),
        "all_rerun_recordings_valid": all(row.get("rerun_verification", {}).get("valid") for row in rows),
        "results": rows,
    }
    write_new(args.output / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in (
        "classification", "attempts", "completed_runs", "successes", "all_artifacts_valid", "all_rerun_recordings_valid",
    )}), flush=True)
    return 0 if summary["all_artifacts_valid"] and summary["all_rerun_recordings_valid"] and compatibility["homogeneous_configuration"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
