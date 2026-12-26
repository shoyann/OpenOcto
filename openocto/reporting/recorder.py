"""Auditable artifacts. No generated/synthetic frames or inferred API costs."""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
from pathlib import Path
import re
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4
from urllib.parse import quote

import numpy as np
from PIL import Image

from .outcomes import SCORABLE_STATUSES, validate_outcome
from .protocol import batch_protocol, validate_external_provenance


PUBLIC_CONFIG_KEYS = frozenset({
    "model", "provider", "api_base_url", "mode", "seed", "instruction", "control_step_budget", "max_model_calls",
    "max_no_progress_calls", "max_usd_budget", "api_timeout_seconds", "render_width", "render_height",
    "physics_dt", "perturbation_profile", "multiview", "viewer", "backend", "backend_version", "robot", "asset_revision",
    "software_versions", "input_price_per_million", "output_price_per_million",
    "api_input_price_per_million", "api_output_price_per_million", "reasoning_effort",
    "max_output_tokens", "temperature", "settling_steps", "seeds",
    "versions", "scene_revision", "label", "provenance", "external_operator_model",
    "scenario_id", "scenario_revision", "scenario_name", "scoring_version", "benchmark_protocol", "scenario",
    "capabilities", "safety_constraints",
    "physics_fingerprint",
})
_SECRET_KEY = re.compile(r"(?i)(api[_-]?key|authorization|password|secret|access[_-]?token|refresh[_-]?token|credential)")
_SECRET_TEXT = re.compile(r"(?i)(?:\bsk-[A-Za-z0-9_-]{8,}|\bBearer\s+[A-Za-z0-9._~-]+)")


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump())
    raise TypeError(f"Unsupported artifact value type: {type(value).__name__}")


def sanitize(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    """Defense in depth: credentials never belong in an experiment artifact."""
    value = _jsonable(value)
    if isinstance(value, dict):
        return {key: "[REDACTED]" if _SECRET_KEY.search(key) else sanitize(item, secrets)
                for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        return _SECRET_TEXT.sub("[REDACTED]", value)
    return value


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _page(title: str, content: str) -> str:
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>""" + html.escape(title) + """</title><style>
body{font:16px/1.6 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#183041;background:#f7f9fa}
h1,h2{line-height:1.2}a{color:#006d8f}table{border-collapse:collapse;width:100%;background:white}
td,th{text-align:left;padding:10px 14px;border:1px solid #dce4e8;vertical-align:top;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eaf0f3;padding:16px}
.notice{background:#fff3d4;border-left:4px solid #c98400;padding:14px}video,img{max-width:100%}small{color:#526979}
</style><h1>""" + html.escape(title) + "</h1>" + content + "</html>"


class RunRecorder:
    """Append-only JSONL timeline, real PNG frames, video and a readable report.

    Event hashes detect accidental editing. This is an integrity check, not a
    cryptographic attestation: someone able to rewrite the run can recompute it.
    The full simulator state is kept in a separate privileged artifact when
    supplied by the evaluator, never in the public agent timeline.
    """

    def __init__(self, root_dir: str | Path, public_config: dict[str, Any]):
        self.root_dir = Path(root_dir)
        mode = str(public_config.get("mode", "unknown"))
        seed = int(public_config.get("seed", 0))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        scenario = str(public_config.get("scenario_id", ""))
        scenario_part = re.sub(r"[^A-Za-z0-9_-]", "-", scenario) + "-" if scenario else ""
        self.run_id = f"{stamp}-{scenario_part}{mode}-{seed}-{uuid4().hex[:8]}"
        self.path = self.root_dir / self.run_id
        self.path.mkdir(parents=True, exist_ok=False)
        self.run_dir = self.path
        self.frames_dir = self.path / "frames"
        self.frames_dir.mkdir()
        self._secrets = tuple(filter(None, (os.environ.get("OPENAI_API_KEY"),)))
        self.config = sanitize({k: v for k, v in public_config.items() if k in PUBLIC_CONFIG_KEYS}, self._secrets)
        _write_json(self.path / "config.json", self.config)
        self._previous_hash = "0" * 64
        self._sequence = 0
        self._start = time.monotonic()
        self._frames: list[tuple[float, str]] = []
        self._finished = False
        self.event("run_created", {"run_id": self.run_id, "config": self.config})

    def record_physics_fingerprint(self, fingerprint: dict) -> None:
        """Seal the actual loaded configuration before the trial starts."""
        from openocto.physics_fingerprint import validate_physics_fingerprint
        if self._finished or "physics_fingerprint" in self.config:
            raise RuntimeError("Physical configuration can only be recorded once before finalization")
        fingerprint = sanitize(fingerprint, self._secrets)
        validate_physics_fingerprint(fingerprint)
        self.config["physics_fingerprint"] = fingerprint
        _write_json(self.path / "config.json", self.config)
        self.event("physics_configuration", {"physics_fingerprint": fingerprint})

    def event(self, kind: str, payload: dict[str, Any]) -> None:
        if self._finished:
            raise RuntimeError("Cannot append to a finished experiment")
        record = {
            "sequence": self._sequence,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "wall_seconds": time.monotonic() - self._start,
            "kind": sanitize(kind, self._secrets),
            "payload": sanitize(payload, self._secrets),
            "previous_hash": self._previous_hash,
        }
        digest = hashlib.sha256(_canonical(record)).hexdigest()
        record["sha256"] = digest
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(_canonical(record).decode("utf-8") + "\n")
        self._previous_hash = digest
        self._sequence += 1

    def frame(self, rgb: np.ndarray, sim_time: float) -> None:
        if self._finished:
            raise RuntimeError("Cannot append to a finished experiment")
        pixels = np.asarray(rgb)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
            raise ValueError("Frame must be a genuine H×W×3 uint8 RGB observation")
        if not math.isfinite(sim_time) or sim_time < 0:
            raise ValueError("Simulation frame time must be finite and nonnegative")
        if self._frames and sim_time < self._frames[-1][0]:
            raise ValueError("Simulation frame timestamps must be monotonic")
        name = f"frames/{len(self._frames):06d}.png"
        Image.fromarray(pixels).save(self.path / name)
        self._frames.append((float(sim_time), name))
        self.event("frame", {"path": name, "simulated_seconds": float(sim_time)})

    def _video(self) -> str | None:
        if not self._frames:
            return None
        import imageio.v2 as imageio

        # Resample actual timestamped observations onto a fixed 20 fps timeline.
        # Gaps hold the last observed frame; no synthetic/interpolated pixels.
        fps = 20
        writer = imageio.get_writer(str(self.path / "video.mp4"), fps=fps,
                                    codec="libx264", macro_block_size=1,
                                    ffmpeg_log_level="error")
        try:
            first = self._frames[0][0]
            last = self._frames[-1][0]
            cursor = 0
            cached = None
            cached_index = -1
            count = max(1, int(round((last - first) * fps)) + 1)
            for index in range(count):
                timestamp = first + index / fps
                while cursor + 1 < len(self._frames) and self._frames[cursor + 1][0] <= timestamp:
                    cursor += 1
                if cursor != cached_index:
                    cached = imageio.imread(self.path / self._frames[cursor][1])
                    cached_index = cursor
                writer.append_data(cached)
        finally:
            writer.close()
        return "video.mp4"

    def finish(self, metrics: dict[str, Any]) -> dict[str, str]:
        if self._finished:
            raise RuntimeError("Experiment is already finalized")
        result = sanitize({**self.config, **metrics, "run_id": self.run_id}, self._secrets)
        result.setdefault("api_cost_usd", None)
        result["frame_count"] = len(self._frames)
        try:
            result["video"] = self._video()
        except Exception as exc:
            result["video"] = None
            # Keep the original PNGs; an export error never changes task score.
            result["video_export_error"] = sanitize(f"{type(exc).__name__}: {exc}", self._secrets)
            self.event("export_error", {"artifact": "video", "error": result["video_export_error"]})
        self.event("run_finished", result)
        _write_json(self.path / "result.json", result)
        _write_json(self.path / "frames.json", [{"simulated_seconds": stamp, "path": path}
                                                 for stamp, path in self._frames])
        self._report(result)
        manifest = {
            "schema": "openocto-artifact-manifest-v1",
            "run_id": self.run_id,
            "event_count": self._sequence,
            "final_event_hash": self._previous_hash,
            "files": {str(path.relative_to(self.path)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in sorted(self.path.rglob("*")) if path.is_file()},
        }
        _write_json(self.path / "manifest.json", manifest)
        self._finished = True
        return {"run_dir": str(self.path), "report": str(self.path / "report.html"),
                "result": str(self.path / "result.json"), "events": str(self.path / "events.jsonl"),
                "video": str(self.path / "video.mp4") if result["video"] else ""}

    def _report(self, result: dict[str, Any]) -> None:
        mode = result.get("mode", "unknown")
        live = result.get("live_model") is True
        if mode == "engineering":
            notice = "Engineering controller test. No GPT autonomy or official benchmark score."
        elif mode == "assistant":
            notice = "External assistant experiment. Decisions were supplied by the current chat through the public image/action bridge. Independent physical scoring is diagnostic; this is not an official OpenAI API benchmark."
        elif mode == "sandbox":
            notice = "Exploratory sandbox run. The instruction has no official benchmark score."
        elif not live:
            notice = "Live GPT execution was not verified. This run cannot establish live-model benchmark acceptance."
        else:
            notice = "Benchmark run. Success is the independent physical evaluator result."
        rows = "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(json.dumps(v, ensure_ascii=False))}</td></tr>"
                       for k, v in result.items() if k not in {"instruction", "software_versions"})
        media = ""
        if result.get("video"):
            media = '<h2>Actual simulation replay</h2><video controls preload="metadata" src="video.mp4"></video>'
        elif self._frames:
            media = f'<h2>Final recorded frame</h2><img alt="Actual simulator observation" src="{self._frames[-1][1]}">'
        content = f'<p class="notice">{html.escape(notice)}</p><p>{html.escape(str(result.get("instruction", "")))}</p>'
        content += '<p><a href="result.json">Result JSON</a> · <a href="config.json">Resolved configuration</a> · <a href="events.jsonl">Action timeline</a> · <a href="manifest.json">Integrity manifest</a></p>'
        content += "<table>" + rows + "</table>" + media
        content += "<h2>Decision notes and public actions</h2>"
        for line in (self.path / "events.jsonl").read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event["kind"] in {"frame", "run_created", "run_finished", "progress", "completed",
                                 "control_step", "observation", "policy_transcript_delta", "trial_record"}:
                continue
            content += f'<h3>{html.escape(event["kind"])}</h3><pre>{html.escape(json.dumps(event["payload"], ensure_ascii=False, indent=2))}</pre>'
        content += "<p><small>Notes are available tool calls and short explanations, not hidden model reasoning. Cost is unknown unless supplied from verified pricing.</small></p>"
        title = result.get("scenario_name") or str(result.get("scenario_id", "LAB-001 (legacy)")).upper()
        (self.path / "report.html").write_text(_page(f"OpenOcto · {title} experiment", content), encoding="utf-8")


def verify_run(run_dir: str | Path) -> dict[str, Any]:
    """Raise ValueError on missing, altered, reordered or truncated artifacts."""
    root = Path(run_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict)
            or not {"config.json", "result.json", "events.jsonl"}.issubset(manifest["files"])):
        raise ValueError("Manifest must cover result.json, config.json and events.jsonl")
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Artifact manifest path escapes the run directory")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Artifact hash mismatch: {name}")
    with (root / "events.jsonl").open(encoding="utf-8") as lines:
        count = verify_event_log(lines, manifest)
    # Validate recorded snapshots, never reconstruct old runs from current code.
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    result = json.loads((root / "result.json").read_text(encoding="utf-8"))
    validate_recorded_snapshots(config, result)
    return {"valid": True, "files": len(manifest["files"]), "events": count}


def verify_event_log(lines, manifest: dict[str, Any]) -> int:
    """Check sequence, links and final seal for a directory or a bundled trial."""
    previous = "0" * 64
    count = 0
    for line in lines:
        record = json.loads(line)
        if not isinstance(record, dict) or type(record.get("sequence")) is not int:
            raise ValueError("Malformed event record")
        digest = record.pop("sha256", None)
        if record["sequence"] != count or record.get("previous_hash") != previous:
            raise ValueError("Broken event sequence")
        if hashlib.sha256(_canonical(record)).hexdigest() != digest:
            raise ValueError("Broken event hash")
        previous = digest
        count += 1
    if (not count or type(manifest.get("event_count")) is not int
            or count != manifest["event_count"] or previous != manifest.get("final_event_hash")):
        raise ValueError("Truncated event log")
    return count


def validate_recorded_snapshots(config: dict[str, Any], result: dict[str, Any]) -> None:
    """Check recorded identities without reconstructing or re-scoring a trial."""
    if not isinstance(config, dict) or not isinstance(result, dict):
        raise ValueError("Run configuration and result must be objects")
    validate_external_provenance(result)
    # Preflight blockers have no physical config; their result still validates
    # the external source manifest. Executed configs must agree independently.
    if config.get("physics_fingerprint") is not None:
        validate_external_provenance(config)
    config_provenance, result_provenance = config.get("provenance"), result.get("provenance")
    config_external = config_provenance.get("external_scenario") if isinstance(config_provenance, dict) else None
    result_external = result_provenance.get("external_scenario") if isinstance(result_provenance, dict) else None
    if config_external != result_external:
        raise ValueError("Config and result external scenario provenance disagree")
    if config.get("physics_fingerprint") is not None or result.get("physics_fingerprint") is not None:
        from openocto.physics_fingerprint import validate_physics_fingerprint
        digest = validate_physics_fingerprint(config.get("physics_fingerprint"))
        validate_physics_fingerprint(result.get("physics_fingerprint"))
        if config["physics_fingerprint"] != result["physics_fingerprint"]:
            raise ValueError("Config and result physics fingerprints disagree")
        if result.get("physics_configuration_unchanged") is True and result.get("physics_fingerprint_final_sha256") != digest:
            raise ValueError("Final physics fingerprint disagrees with the unchanged configuration claim")


# The legacy official protocol is specific to Responses. Other wire protocols
# have their own fixed-seed summaries and cannot be promoted to official runs.
PROVIDER_SOURCES = {
    "openai-chat-api": ("openai", "openai-chat"),
    **{f"{name}-api": (name,) for name in ("anthropic", "gemini", "openrouter", "openai-compat", "vla-http")},
}


def aggregate_runs(
    run_dirs: list[str | Path], output_dir: str | Path, *,
    protocol: dict[str, Any] | None = None, provider_batch: bool = False,
) -> dict[str, Any]:
    """Summarize one recorded scenario protocol without treating blockers as failure."""

    def asset_hash(record: dict[str, Any]) -> Any:
        provenance = record.get("provenance")
        return provenance.get("asset_sha256") if isinstance(provenance, dict) else None

    def scoring_version(record: dict[str, Any]) -> str | None:
        evaluation = record.get("privileged_evaluation")
        value = evaluation.get("scoring_version") if isinstance(evaluation, dict) else None
        return value if isinstance(value, str) and value.strip() else None

    records = []
    for path in run_dirs:
        verify_run(path)
        result = json.loads((Path(path) / "result.json").read_text(encoding="utf-8"))
        records.append(result)
    benchmark = [r for r in records if r.get("mode") == "benchmark"]
    protocol, protocol_issues, homogeneous_protocol = batch_protocol(benchmark, protocol)
    expected = tuple(protocol["seeds"])
    expected_count = len(expected)
    instruction = protocol["instruction"]
    # The physical snapshot is checked separately from full-source provenance so
    # reporting-only edits do not invalidate a measured physical configuration.
    from .protocol import physics_compatibility
    physics = physics_compatibility(benchmark)
    signature_keys = ("backend", "backend_version", "model", "robot", "physics_timestep_seconds",
                      "control_step_budget", "max_output_tokens", "reasoning_effort", "temperature",
                      "max_model_calls", "max_no_progress_calls", "api_timeout_seconds", "viewer", "render_width",
                      "render_height", "scene_revision", "instruction", "task_instruction", "decision_source",
                      "scenario_id", "scenario_revision", "scoring_version", "benchmark_protocol",
                      "provider", "api_base_url", "multiview", "perturbation_profile")
    signatures = {_canonical({**{k: r.get(k) for k in signature_keys}, "asset_sha256": asset_hash(r)})
                  for r in benchmark}
    seeds = [r.get("seed") for r in benchmark]
    homogeneous_config = len(signatures) <= 1 and all(
        all(r.get(k) for k in ("backend", "backend_version", "model", "robot")) for r in benchmark)
    complete_seeds = all(isinstance(seed, int) and not isinstance(seed, bool) for seed in seeds) and sorted(seeds) == sorted(expected)
    executed = [r for r in benchmark if r.get("live_model") is True and r.get("model_calls", 0) > 0
                and r.get("successful_model_responses", 0) > 0 and r.get("control_steps", 0) > 0]
    scored = [r for r in executed if r.get("status") in SCORABLE_STATUSES
              and isinstance(r.get("success"), bool)]
    issues = [*protocol_issues, *physics["physics_validation_issues"]]
    if not homogeneous_config:
        issues.append("Actual backend, asset, timestep, task, model or execution configuration (including viewer) differs or is missing")
    versions = {scoring_version(r) for r in executed}
    scorer_valid = not executed or (len(versions) == 1 and None not in versions)
    if not scorer_valid:
        issues.append("Executed/scored trials require one matching nonempty independent scoring version")
    for r in benchmark:
        instructions = (r.get("instruction"), r.get("task_instruction"))
        if any(value is not None and value != instruction for value in instructions):
            issues.append("The official benchmark instruction must remain fixed")
            break
        if r.get("physics_dt") is not None and r.get("physics_timestep_seconds") is not None and r["physics_dt"] != r["physics_timestep_seconds"]:
            issues.append("Configured and measured physics timestep fields disagree")
            break
    for r in executed:
        if not isinstance(asset_hash(r), str) or not asset_hash(r).strip() or not r.get("physics_timestep_seconds"):
            issues.append("Executed trials require an asset fingerprint and actual physics_timestep_seconds")
            break
        if provider_batch:
            providers = PROVIDER_SOURCES.get(str(r.get("decision_source")), ())
            if r.get("provider") not in providers:
                issues.append("Provider benchmark requires a matching provider and recorded transport")
                break
        elif (r.get("decision_source") != "openai-responses-api"
              or r.get("provider") not in (None, "auto", "openai")
              or r.get("multiview") or r.get("max_usd_budget") is not None
              or not str(r.get("model", "")).removeprefix("openai/").startswith("gpt-")):
            issues.append("Executed official trials require the OpenAI Responses GPT policy")
            break
        if r.get("task_instruction") != instruction or not r.get("control_step_budget") or not r.get("max_output_tokens"):
            issues.append("Executed trials require the fixed task and recorded action/model budgets")
            break
    for r in benchmark:
        outcome = validate_outcome(r)
        if not outcome["valid"]:
            issues.extend(outcome["issues"])
            break
    homogeneous = homogeneous_config and scorer_valid and (homogeneous_protocol or not benchmark) and not issues
    successes = sum(r.get("success") is True for r in scored)
    eligible = homogeneous and complete_seeds and len(executed) == expected_count and len(scored) == expected_count
    statuses = {r.get("status") for r in benchmark}
    if eligible:
        status = "success" if successes else "task_failure"
        reason = "fixed_seed_trials_scored"
    elif "cancelled" in statuses:
        status, reason = "cancelled", "benchmark_interrupted_by_operator"
    elif "safety_abort" in statuses:
        status, reason = "safety_abort", "benchmark_stopped_for_physical_safety"
    elif "technical_abort" in statuses:
        status, reason = "technical_abort", "benchmark_contains_infrastructure_abort"
    elif not homogeneous:
        status, reason = "technical_abort", "incompatible_or_missing_benchmark_configuration"
    elif not executed:
        status, reason = "blocked", "no_live_trials_executed"
    else:
        status, reason = "blocked", "fixed_seed_benchmark_not_complete"
    from openocto.agents.pricing import BudgetGuard
    totals = BudgetGuard()
    for record in benchmark:
        totals.reconcile(record)
    summary = {
        **physics,
        "spent_estimated_usd": round(totals.spent_usd, 8),
        "cost_unverified": totals.unmetered,
        "schema": "openocto-benchmark-summary-v1" if protocol["protocol_revision"].endswith("legacy-v0.1") else "openocto-benchmark-summary-v2",
        "scenario_id": protocol["scenario_id"], "scenario_revision": protocol["scenario_revision"],
        "benchmark_protocol": protocol, "expected_seeds": list(expected), "expected_trial_count": expected_count,
        "legacy_protocol": protocol["protocol_revision"].endswith("legacy-v0.1"),
        "homogeneous_scenario_protocol": homogeneous_protocol,
        "status": status, "termination_reason": reason,
        "success": bool(successes) if eligible else None,
        "recorded_trials": len(benchmark), "live_executed_trials": len(executed),
        "scored_trials": len(scored), "successes": successes if homogeneous else None,
        "success_rate_scored": successes / len(scored) if scored and homogeneous else None,
        "success_rate_all_seeds": successes / expected_count if eligible else None,
        "success_rate_all_ten": successes / 10 if eligible and expected_count == 10 else None,
        "homogeneous_configuration": homogeneous, "complete_fixed_seed_set": complete_seeds,
        "scoring_versions": sorted(version for version in versions if version is not None),
        "validation_issues": issues,
        "batch_kind": "provider" if provider_batch else "official_responses",
        "provider_batch_complete": eligible and provider_batch,
        "official_batch_complete": eligible and not provider_batch,
        "decision_source": benchmark[0].get("decision_source") if benchmark and homogeneous else None,
        "acceptance": "passed" if eligible and successes > 0 else "failed" if eligible else "blocked_or_not_verified",
        "excluded_exploratory_or_engineering": len(records) - len(benchmark),
        "excluded_nonbenchmark": len(records) - len(benchmark),
        "trials": [{**{k: r.get(k) for k in ("run_id", "mode", "scenario_id", "scenario_revision", "seed", "status", "success", "termination_reason", "backend", "backend_version", "model", "live_model", "control_steps", "model_calls", "wall_seconds", "simulated_seconds", "api_cost_usd")},
                    "asset_sha256": asset_hash(r), "physics_timestep_seconds": r.get("physics_timestep_seconds"),
                    "physics_fingerprint_sha256": (r.get("physics_fingerprint") or {}).get("sha256"),
                    "scoring_version": scoring_version(r)} for r in records],
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if provider_batch:
        summary["schema"] = "openocto-provider-benchmark-v1"
    _write_json(output / "aggregate.json", summary)
    content = '<p class="notice">Engineering, external assistant and exploratory runs are excluded. Blocked and technical outcomes remain distinguishable. Physics backends are never pooled.</p>'
    if provider_batch:
        content += '<p class="notice">Provider benchmark. Excluded from official Responses results.</p>'
    content += f'<pre>{html.escape(json.dumps({k: v for k, v in summary.items() if k != "trials"}, indent=2))}</pre>'
    content += "<table><tr><th>Seed</th><th>Status</th><th>Success</th><th>Reason</th><th>Model calls</th><th>Control steps</th><th>Report</th></tr>"
    for r, path in zip(records, run_dirs, strict=True):
        link = quote(Path(os.path.relpath(Path(path) / "report.html", output)).as_posix(), safe="/.")
        content += "<tr>" + "".join(f"<td>{html.escape(str(r.get(k)))}</td>" for k in ("seed", "status", "success", "termination_reason", "model_calls", "control_steps")) + f'<td><a href="{link}">Trial artifacts</a></td></tr>'
    content += '</table><p><a href="aggregate.json">Machine-readable aggregate</a></p>'
    (output / "aggregate.html").write_text(_page(f"OpenOcto · {protocol['scenario_id'].upper()} {expected_count}-seed benchmark", content), encoding="utf-8")
    return summary
