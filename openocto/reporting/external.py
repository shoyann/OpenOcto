"""Independent summaries of external Codex decisions; never API benchmark results."""

from __future__ import annotations

from collections import Counter
import html
import json
import math
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .recorder import _canonical, _page, _write_json, sanitize, verify_run
from .protocol import batch_protocol, physics_compatibility


CONFIG_KEYS = (
    "mode", "model", "decision_source", "external_operator_model", "backend", "backend_version",
    "robot", "asset_revision", "scene_revision", "instruction", "physics_dt", "control_step_budget",
    "max_no_progress_calls", "viewer", "render_width", "render_height",
    "scenario_id", "scenario_revision", "scoring_version", "benchmark_protocol",
)
SCORABLE_STATUSES = frozenset({"success", "task_failure", "budget_exhausted"})
TOTAL_KEYS = (
    "control_steps", "external_decisions", "external_waiting_seconds", "simulated_seconds",
    "wall_seconds", "manipulation_attempts", "recovery_actions", "model_calls", "http_requests",
    "successful_model_responses", "api_cost_usd",
)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _scoring_version(record: dict[str, Any]) -> str | None:
    evaluation = record.get("privileged_evaluation")
    value = evaluation.get("scoring_version") if isinstance(evaluation, dict) else None
    return value if isinstance(value, str) and value.strip() else None


def aggregate_external_runs(run_dirs: list[str | Path], output_dir: str | Path, *, protocol: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify and report a recorded fixed-seed external-operator experiment batch.

    Missing, interrupted and corrupt runs are represented explicitly. Counts
    from incompatible configurations are not pooled. Model identity is a
    configured external actor label, not an OpenAI API response attestation.
    This function only reads finalized runs and writes derived report files.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records: list[tuple[Path, dict[str, Any]]] = []
    invalid_artifacts: list[dict[str, str]] = []
    finalization_audits: dict[Path, Path] = {}
    for source in run_dirs:
        path = Path(source)
        try:
            verify_run(path)
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            audit_pointer = manifest.get("finalization_audit")
            if audit_pointer is not None:
                if not isinstance(audit_pointer, str) or not audit_pointer.strip():
                    raise ValueError("Finalization audit must be a nonempty relative file path")
                audit_path = (path / audit_pointer).resolve()
                if not audit_path.is_relative_to(path.resolve()) or not audit_path.is_file():
                    raise ValueError("Finalization audit is missing or escapes its run directory")
                if audit_pointer not in manifest["files"]:
                    raise ValueError("Finalization audit is not covered by the verified manifest")
                finalization_audits[path] = audit_path
            record = json.loads((path / "result.json").read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError("Run result must be a JSON object")
            records.append((path, record))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            invalid_artifacts.append({"path": str(path), "status": "artifact_invalid",
                                      "error": sanitize(f"{type(exc).__name__}: {exc}")})

    external = [(path, r) for path, r in records if r.get("mode") == "assistant"]
    excluded = [{"path": str(path), "mode": r.get("mode"), "seed": r.get("seed")}
                for path, r in records if r.get("mode") != "assistant"]
    protocol, protocol_issues, homogeneous_protocol = batch_protocol([r for _, r in external], protocol)
    expected = tuple(protocol["seeds"])
    expected_count = len(expected)
    physics = physics_compatibility([r for _, r in external])
    issues: list[str] = [*protocol_issues, *physics["physics_validation_issues"]]
    if invalid_artifacts:
        issues.append("One or more run manifests or artifacts failed verification")
    if excluded:
        issues.append("Non-assistant runs were supplied and excluded")

    seeds = [r.get("seed") for _, r in external]
    valid_integer_seeds = [seed for seed in seeds if isinstance(seed, int) and not isinstance(seed, bool)]
    if len(valid_integer_seeds) != len(seeds):
        issues.append("One or more trials have an invalid or missing seed")
    counts = Counter(valid_integer_seeds)
    missing_seeds = [seed for seed in expected if counts[seed] == 0]
    duplicate_seeds = sorted(seed for seed, count in counts.items() if count > 1)
    unexpected_seeds = sorted(set(valid_integer_seeds) - set(expected))
    if duplicate_seeds:
        issues.append("Duplicate trial seeds cannot establish a fixed-seed batch")
    if unexpected_seeds:
        issues.append("Trials outside the recorded scenario seed set were supplied")
    complete_seed_set = len(external) == expected_count and sorted(valid_integer_seeds) == sorted(expected)

    scoring_versions = {_scoring_version(r) for _, r in external}
    homogeneous_scoring = bool(external) and len(scoring_versions) == 1 and None not in scoring_versions
    if external and not homogeneous_scoring:
        issues.append("Independent scoring version differs or is missing; results from different scorers cannot be pooled")
    signatures = {_canonical({**{key: r.get(key) for key in CONFIG_KEYS},
                              "asset_sha256": (r.get("provenance") or {}).get("asset_sha256"),
                              "scoring_version": _scoring_version(r)}) for _, r in external}
    required_identity = ("model", "decision_source", "external_operator_model", "backend", "backend_version", "robot",
                         "physics_dt", "control_step_budget", "instruction", "scene_revision", "render_width", "render_height")
    homogeneous = bool(external) and physics["homogeneous_physics_configuration"] and homogeneous_protocol and homogeneous_scoring and len(signatures) == 1 and all(
        all(r.get(key) for key in required_identity) for _, r in external)
    if external and not homogeneous:
        issues.append("Backend, operator, model, task or physical configuration (including viewer) differs or is missing")
    identity_valid = bool(external) and all(
        r.get("model") == "codex-session/external" and r.get("decision_source") == "codex-session/external"
        and isinstance(r.get("external_operator_model"), str) and bool(r["external_operator_model"].strip())
        and r.get("live_model") is False
        for _, r in external)
    if external and not identity_valid:
        issues.append("External operator / Codex session identity is not consistently recorded")
    if any(r.get("physics_timestep_seconds") is not None
           and r.get("physics_dt") != r["physics_timestep_seconds"] for _, r in external):
        issues.append("Configured and measured physics timesteps disagree")
    if any(r.get("instruction") != protocol["instruction"] for _, r in external):
        issues.append("External fixed-task instruction differs from the recorded scenario protocol")
    zero_api_calls = bool(external) and all(
        all(_number(r.get(key)) and r[key] == 0 for key in ("model_calls", "http_requests", "successful_model_responses"))
        for _, r in external)
    if external and not zero_api_calls:
        issues.append("Zero OpenAI API calls could not be verified for every external run")

    executed = [(path, r) for path, r in external
                if _number(r.get("external_decisions")) and r["external_decisions"] > 0
                and _number(r.get("control_steps")) and r["control_steps"] > 0]
    scored = [(path, r) for path, r in executed
              if r.get("status") in SCORABLE_STATUSES and isinstance(r.get("success"), bool)]
    for _, record in external:
        status, success = record.get("status"), record.get("success")
        if status in SCORABLE_STATUSES:
            truth = record.get("privileged_evaluation")
            if (not isinstance(success, bool) or (status == "success") is not success
                    or not isinstance(truth, dict) or truth.get("success") is not success):
                issues.append("Scored status disagrees with the independent evaluator result")
                break
        elif success is not None:
            issues.append("Unscored outcomes must not claim a task success or failure")
            break
    compatible = homogeneous and identity_valid and zero_api_calls and not issues
    successes = sum(r["success"] is True for _, r in scored)
    completed = compatible and complete_seed_set and len(scored) == expected_count
    statuses = {r.get("status") for _, r in external}
    if completed:
        status = "success" if successes else "task_failure"
        reason = "fixed_seed_external_assistant_trials_independently_scored"
    elif issues:
        status, reason = "technical_abort", "external_batch_validation_failed"
    elif "cancelled" in statuses:
        status, reason = "cancelled", "external_batch_contains_operator_interruption"
    elif "safety_abort" in statuses:
        status, reason = "safety_abort", "external_batch_contains_physical_safety_abort"
    elif "technical_abort" in statuses:
        status, reason = "technical_abort", "external_batch_contains_infrastructure_abort"
    else:
        status, reason = "incomplete", "external_fixed_seed_batch_not_complete"

    totals = None
    if compatible:
        totals = {key: sum(r[key] for _, r in external) if all(_number(r.get(key)) for _, r in external) else None
                  for key in TOTAL_KEYS}
    trial_keys = (
        "run_id", "seed", "mode", "status", "success", "termination_reason", "model", "decision_source",
        "external_operator_model", "external_operator_provenance", "backend", "backend_version", "robot",
        "scenario_id", "scenario_revision",
        *TOTAL_KEYS,
    )
    trials = []
    reconciliations = []
    for path, r in external:
        row = {key: r.get(key) for key in trial_keys}
        row["artifact_path"] = str(path)
        row["report"] = Path(os.path.relpath(path / "report.html", output)).as_posix()
        row["source_sha256"] = (r.get("provenance") or {}).get("source_sha256")
        row["asset_sha256"] = (r.get("provenance") or {}).get("asset_sha256")
        row["physics_fingerprint_sha256"] = (r.get("physics_fingerprint") or {}).get("sha256")
        row["scoring_version"] = _scoring_version(r)
        audit = finalization_audits.get(path)
        row["finalization_audit"] = Path(os.path.relpath(audit, output)).as_posix() if audit else None
        if audit:
            reconciliations.append({"run_id": r.get("run_id"), "seed": r.get("seed"),
                                    "artifact_path": str(path), "audit": row["finalization_audit"]})
        trials.append(row)
    operators = {r.get("external_operator_model") for _, r in external}
    operator = next(iter(operators)) if len(operators) == 1 else "mixed or unspecified operators"
    label = "GPT-" + operator[4:].replace("-", " ").title() if isinstance(operator, str) and operator.startswith("gpt-") else str(operator)
    summary = {
        **physics,
        "schema": "openocto-external-assistant-summary-v1" if protocol["protocol_revision"].endswith("legacy-v0.1") else "openocto-external-assistant-summary-v2",
        "title": f"External {label} / Codex session",
        "scenario_id": protocol["scenario_id"], "scenario_revision": protocol["scenario_revision"],
        "benchmark_protocol": protocol,
        "legacy_protocol": protocol["protocol_revision"].endswith("legacy-v0.1"),
        "homogeneous_scenario_protocol": homogeneous_protocol,
        "classification": "external_assistant_experiment",
        "official_api_benchmark": False,
        "v0_1_api_acceptance": "not_established_by_external_trials",
        "model_provenance": "The operator model label comes from the external launch configuration; no API response attestation",
        "status": status, "termination_reason": reason,
        "success": bool(successes) if completed else None,
        "expected_seeds": list(expected), "expected_trial_count": expected_count, "recorded_trials": len(external),
        "executed_trials": len(executed), "scored_trials": len(scored),
        "complete_fixed_seed_set": complete_seed_set, "complete_external_batch": completed,
        "missing_seeds": missing_seeds, "duplicate_seeds": duplicate_seeds, "unexpected_seeds": unexpected_seeds,
        "homogeneous_configuration": homogeneous, "external_identity_verified": identity_valid,
        "homogeneous_scoring_version": homogeneous_scoring,
        "scoring_versions": sorted(version for version in scoring_versions if version is not None),
        "scoring_version": next(iter(scoring_versions)) if homogeneous_scoring else None,
        "zero_api_calls_verified": zero_api_calls,
        "successes": successes if compatible else None,
        "success_rate_scored": successes / len(scored) if compatible and scored else None,
        "success_rate_all_seeds": successes / expected_count if completed else None,
        "success_rate_all_ten": successes / 10 if completed and expected_count == 10 else None,
        "outcome_counts": dict(sorted(Counter(str(r.get("status")) for _, r in external).items())),
        "totals": totals,
        "time_note": "External waiting includes operator reasoning and transport/tool turnaround; it is not measured model inference latency. wall_seconds ends after simulation/model completion and resource shutdown, before final video encoding and report generation",
        "validation_issues": issues, "invalid_artifacts": invalid_artifacts, "excluded_runs": excluded,
        "integrity_reconciliations": reconciliations,
        "trials": trials,
    }
    _write_json(output / "external-aggregate.json", summary)
    _write_external_report(output, summary)
    return summary


def _write_external_report(output: Path, summary: dict[str, Any]) -> None:
    content = '<p class="notice">' + html.escape(summary["title"]) + ' experiment. These trials are independently scored physical runs and are excluded from the official OpenAI API benchmark. They do not establish live-API acceptance.</p>'
    essentials = {key: summary[key] for key in ("status", "recorded_trials", "executed_trials", "scored_trials", "successes",
                 "scenario_id", "scenario_revision", "expected_seeds", "success_rate_all_seeds", "complete_external_batch", "missing_seeds", "duplicate_seeds",
                 "homogeneous_configuration", "scoring_version", "homogeneous_scoring_version",
                 "physics_compatibility_basis", "physics_configuration_verified", "physics_fingerprint_sha256",
                 "zero_api_calls_verified", "totals", "validation_issues")}
    content += "<pre>" + html.escape(json.dumps(essentials, indent=2, ensure_ascii=False)) + "</pre>"
    content += f'<p>{html.escape(summary["model_provenance"])}. {html.escape(summary["time_note"])}.</p>'
    if summary["integrity_reconciliations"]:
        content += (f'<p class="notice">Integrity disclosure: {len(summary["integrity_reconciliations"])} trial manifest(s) '
                    'were explicitly reconciled after Rerun recording finalization. The preserved original manifests '
                    'and per-trial audits document the change; this report does not hide or replace that audit trail.</p><ul>')
        for audit in summary["integrity_reconciliations"]:
            content += f'<li><a href="{quote(audit["audit"], safe="/.")}">Seed {html.escape(str(audit["seed"]))}: Rerun finalization audit</a></li>'
        content += "</ul>"
    content += "<table><tr><th>Seed</th><th>Status</th><th>Independent success</th><th>Decisions</th><th>Physics steps</th><th>Simulated / wall seconds</th><th>Reason</th><th>Artifacts</th></tr>"
    for row in summary["trials"]:
        content += "<tr>" + "".join(f"<td>{html.escape(str(row.get(key)))}</td>" for key in ("seed", "status", "success", "external_decisions", "control_steps"))
        content += f'<td>{html.escape(str(row.get("simulated_seconds")))} / {html.escape(str(row.get("wall_seconds")))}</td>'
        content += f'<td>{html.escape(str(row.get("termination_reason")))}</td><td><a href="{quote(row["report"], safe="/.")}">Trial report</a>'
        if row["finalization_audit"]:
            content += f'<br><a href="{quote(row["finalization_audit"], safe="/.")}">Finalization audit</a>'
        content += "</td></tr>"
    for seed in summary["missing_seeds"]:
        content += f'<tr><td>{seed}</td><td>missing</td><td colspan="6">No verified record supplied; no success or failure inferred.</td></tr>'
    content += "</table>"
    if summary["invalid_artifacts"] or summary["excluded_runs"]:
        content += "<h2>Rejected inputs</h2><pre>" + html.escape(json.dumps({"invalid_artifacts": summary["invalid_artifacts"], "excluded_runs": summary["excluded_runs"]}, indent=2)) + "</pre>"
    content += '<p><a href="external-aggregate.json">Machine-readable external experiment aggregate</a></p>'
    (output / "external-aggregate.html").write_text(_page(summary["title"], content), encoding="utf-8")
