"""Read-only workbench views of finalized experiment evidence.

Inspection never reconstructs a historical scenario or repairs its artifacts.
Comparisons use the same compatibility gates as the command-line reports.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

from .outcomes import SCORABLE_STATUSES, validate_outcome
from .protocol import batch_protocol, physics_compatibility
from .recorder import PROVIDER_SOURCES, aggregate_runs, sanitize, verify_run


def engineering_compatibility(records: list[dict]) -> dict:
    """Read-only gate shared with the physical validation script."""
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
    for record in records:
        outcome = validate_outcome(record)
        if not outcome["valid"]:
            issues.extend(outcome["issues"])
            break
    compatible = bool(records) and homogeneous_protocol and len(signatures) == 1 and not issues
    return {
        **physics,
        "schema": "openocto-engineering-compatibility-v1",
        "recorded_trials": len(records), "homogeneous_configuration": compatible,
        "homogeneous_scenario_protocol": homogeneous_protocol,
        "recorded_viewer_settings": [json.loads(value) for value in sorted({json.dumps(record.get("viewer")) for record in records})],
        "successes": sum(record.get("status") in SCORABLE_STATUSES and record.get("success") is True
                         for record in records) if compatible else None,
        "validation_issues": issues,
    }


def resolve_run(output_dir: str | Path, run_key: str) -> Path:
    """Only a relative, non-hidden directory inside the configured output root."""
    relative = Path(run_key)
    if (not run_key or len(run_key) > 1024 or "\\" in run_key or relative.is_absolute()
            or any(part.startswith(".") for part in relative.parts)):
        raise ValueError("Run identifier must name a non-hidden directory inside the output directory")
    root = Path(output_dir).resolve()
    try:
        path = (root / relative).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("Run directory cannot be resolved inside the output directory") from exc
    if path == root or not path.is_relative_to(root) or not path.is_dir():
        raise ValueError("Run directory not found inside the output directory")
    return path


def _read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def inspect_run(output_dir: str | Path, run_key: str) -> dict[str, Any]:
    path = resolve_run(output_dir, run_key)
    result, config, manifest, verification = {}, {}, {}, {"valid": False}
    try:
        for name in ("result.json", "config.json", "manifest.json", "events.jsonl"):
            if not (path / name).resolve().is_relative_to(path):
                raise ValueError("Required artifact escapes its run directory")
        result = _read_object(path / "result.json")
        config = _read_object(path / "config.json")
        manifest = _read_object(path / "manifest.json")
        if not {"result.json", "config.json", "events.jsonl"}.issubset(manifest.get("files", {})):
            raise ValueError("Manifest must cover result.json, config.json and events.jsonl")
        verification = verify_run(path)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        verification = {"valid": False, "error": f"{type(exc).__name__}: {exc}"}
    physics = None
    if verification["valid"]:
        try:
            physics = physics_compatibility([result])
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            physics = {"physics_configuration_verified": False, "physics_compatibility_basis": "invalid",
                       "physics_validation_issues": [f"Invalid recorded physics configuration: {exc}"]}
    mode = result.get("mode")
    classification = {
        "engineering": "Engineering diagnostic; excluded from the official API benchmark",
        "assistant": "External assistant experiment; excluded from the official API benchmark",
        "sandbox": "Exploratory instruction; excluded from the official API benchmark",
        "benchmark": "Benchmark protocol trial; official batch completion requires the full compatible fixed-seed set",
    }.get(mode, "Unknown or historical mode; no benchmark eligibility inferred")
    if mode == "benchmark" and str(result.get("decision_source")) in PROVIDER_SOURCES:
        classification = "Provider benchmark trial; excluded from the official Responses benchmark"
    outcome = ({"checked": True, **validate_outcome(result)} if verification["valid"] else
               {"checked": False, "valid": None, "scored": False, "success": None,
                "issues": ["Artifact integrity must be verified before checking the recorded outcome"]})
    outcome_type = ("unverified_artifact" if not outcome["checked"] else
                    "unverified_outcome" if not outcome["valid"] else
                    "scored_task_outcome" if outcome["scored"] else
                    f"unscored_{result['status']}")
    # Links are constructed from known artifact names, never from result-supplied URLs.
    names = ("report.html", "result.json", "config.json", "manifest.json", "events.jsonl", "video.mp4", "replay.rrd")
    names += tuple(p.relative_to(path).as_posix() for p in sorted((path / "inspect").glob("*"))
                   if p.is_file() and p.suffix in {".json", ".jsonl", ".eval", ".txt"})
    links = {name: f"/artifacts/{quote(run_key, safe='/')}/{quote(name, safe='/')}"
             for name in names if (path / name).is_file() and (path / name).resolve().is_relative_to(path)}
    replay = f"openocto replay {shlex.quote(str(path / 'replay.rrd'))}" if "replay.rrd" in links else None
    telemetry = None
    grounding_timeline = []
    if verification["valid"]:
        try:
            from openocto.analytics.taxonomy import extract_grounding_timeline, summarize_run_telemetry
            telemetry = summarize_run_telemetry(path, result)
            grounding_timeline = extract_grounding_timeline(path)
        except Exception:
            telemetry = None
            grounding_timeline = []
    return sanitize({"run_key": run_key, "verification": verification, "classification": classification,
                     "outcome_type": outcome_type, "outcome_verification": outcome,
                     "physics": physics, "result": result, "config": config, "artifacts": links,
                     "artifact_verification": {name: bool(verification["valid"] and name in manifest.get("files", {}))
                                               for name in links},
                     "telemetry": telemetry, "grounding_timeline": grounding_timeline,
                     "replay_command": replay}, tuple(filter(None, [os.environ.get("OPENAI_API_KEY")])))


def compare_runs(output_dir: str | Path, run_keys: list[str]) -> dict[str, Any]:
    """Inspect 2–4 records, preserving incompatible columns without pooling them."""
    if not 2 <= len(run_keys) <= 4 or len(set(run_keys)) != len(run_keys):
        raise ValueError("Select two to four distinct finalized trials")
    details = [inspect_run(output_dir, key) for key in run_keys]
    response: dict[str, Any] = {"runs": details, "pooling_allowed": False, "summary": None,
                                "validation_issues": []}
    if any(not row["verification"]["valid"] for row in details):
        response["validation_issues"] = ["Every selected run must pass artifact verification before pooling"]
        return response
    records = [row["result"] for row in details]
    modes = {record.get("mode") for record in records}
    if len(modes) != 1:
        response["validation_issues"] = ["Different execution modes cannot be pooled"]
        return response
    mode = next(iter(modes))
    paths = [resolve_run(output_dir, key) for key in run_keys]
    try:
        if mode == "engineering":
            summary = engineering_compatibility(records)
        elif mode in {"benchmark", "assistant"}:
            from .external import aggregate_external_runs
            aggregate = aggregate_runs if mode == "benchmark" else aggregate_external_runs
            # These mature gates write derived reports. Their temporary outputs
            # never touch the original experiments and disappear after this call.
            with TemporaryDirectory(prefix="openocto-comparison-") as temporary:
                if mode == "benchmark":
                    provider_batch = all(str(r.get("decision_source")) in PROVIDER_SOURCES for r in records)
                    summary = aggregate(paths, temporary, provider_batch=provider_batch)
                else:
                    summary = aggregate(paths, temporary)
        else:
            response["validation_issues"] = ["Exploratory or unknown modes have no pooled benchmark score"]
            return response
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        response["validation_issues"] = [f"Recorded compatibility validation failed: {exc}"]
        return response
    response.update(summary=summary, validation_issues=summary.get("validation_issues", []),
                    pooling_allowed=bool(summary.get("homogeneous_configuration"))
                    and not summary.get("validation_issues"))
    return sanitize(response, tuple(filter(None, [os.environ.get("OPENAI_API_KEY")])))
