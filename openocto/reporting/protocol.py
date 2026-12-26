"""Read recorded protocol snapshots without consulting today's scenario registry."""
from __future__ import annotations

import json
import math
import re
from typing import Any

from openocto.physics_fingerprint import validate_digest_manifest, validate_physics_fingerprint


LEGACY_INSTRUCTION = "Identify the red and blue sample vials and place each into the tray matching its color."
LEGACY_SEEDS = tuple(range(1000, 1010))


def validate_external_provenance(record: dict[str, Any]) -> None:
    """Cross-check recorded plugin identity without loading installed code."""
    provenance = record.get("provenance")
    external = provenance.get("external_scenario") if isinstance(provenance, dict) else None
    fingerprint = record.get("physics_fingerprint")
    dependencies = None
    if isinstance(fingerprint, dict):
        configuration = fingerprint.get("configuration")
        if not isinstance(configuration, dict):
            raise ValueError("Malformed physics fingerprint configuration")
        implementation = configuration.get("implementation")
        if not isinstance(implementation, dict):
            raise ValueError("Malformed physics fingerprint implementation")
        dependencies = implementation.get("external_dependencies")
    if external is None and dependencies is None:
        return
    if external is None:
        raise ValueError("External physical dependencies require recorded plugin provenance")
    if not isinstance(external, dict):
        raise ValueError("Malformed external scenario provenance")
    if (external.get("contract_version") != 1 or type(external.get("contract_version")) is not int
            or any(not isinstance(external.get(key), str) or not external[key].strip()
                   for key in ("selector", "distribution", "version", "entry_point"))):
        raise ValueError("Missing external scenario distribution/contract identity")
    manifests = {}
    for key in ("distribution_files", "implementation_source_sha256", "implementation_semantic_sha256", "assets_sha256"):
        try:
            manifests[key] = validate_digest_manifest(external.get(key),
                                                     name_key="path" if key == "distribution_files" else "name",
                                                     allow_empty=key == "assets_sha256")
        except ValueError as exc:
            raise ValueError(f"Malformed external scenario {key}: {exc}") from exc
    if set(manifests["implementation_source_sha256"]) != set(manifests["implementation_semantic_sha256"]):
        raise ValueError("External source and semantic dependency sets disagree")
    if dependencies is None:
        # Startup blockers have no physical snapshot. Successful configuration
        # files also have no result status; only explicit unexecuted results qualify.
        if (record.get("control_steps") == 0 and record.get("success") is None
                and record.get("status") in {"blocked", "cancelled", "technical_abort"}):
            return
        raise ValueError("External scenario is missing its recorded physical dependencies")
    expected = {"contract_version": external["contract_version"],
                "modules": external["implementation_semantic_sha256"], "assets": external["assets_sha256"]}
    if dependencies != expected:
        raise ValueError("External provenance disagrees with recorded physical dependencies")


def physics_compatibility(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare recorded physical identities without reconstructing old worlds.

    V0.1 has no measured physical snapshot. Only an exact full-source and asset
    match can group those historical rows, and that basis is explicitly weaker.
    Scenario-aware executed rows must carry the measured, validated snapshot.
    """
    signatures, issues = set(), []
    for record in records:
        try:
            validate_external_provenance(record)
        except (ValueError, KeyError, TypeError) as exc:
            issues.append(str(exc))
            continue
        fingerprint = record.get("physics_fingerprint")
        if fingerprint is not None:
            try:
                digest = validate_physics_fingerprint(fingerprint)
                identity = fingerprint["configuration"]["scenario"]
                if "applied_perturbation_profile" in record:
                    applied = record["applied_perturbation_profile"]
                    if (not applied or applied != record.get("requested_perturbation_profile")
                            or applied != record.get("perturbation_profile")):
                        raise ValueError("Requested and applied perturbation profiles disagree")
                    sample = fingerprint["configuration"]["world"].get("perturbation")
                    if sample is not None and sample.get("profile") != applied:
                        raise ValueError("Recorded perturbation disagrees with measured physics")
                for key, field in (("scenario_id", "id"), ("scenario_revision", "revision"),
                                   ("scoring_version", "scoring_version")):
                    if key in record and record[key] != identity[field]:
                        raise ValueError(f"Recorded {key} disagrees with the physics fingerprint")
                if record.get("physics_configuration_unchanged") is not True:
                    raise ValueError("Physical configuration was changed or not verified after execution")
                if record.get("physics_fingerprint_final_sha256") != digest:
                    raise ValueError("Final physics fingerprint disagrees with the initial configuration")
                signatures.add(("recorded_physics", digest))
            except (ValueError, KeyError, TypeError) as exc:
                issues.append(str(exc))
            continue
        if (record.get("control_steps", 0) == 0 and record.get("success") is None
                and record.get("status") in {"blocked", "cancelled", "technical_abort"}):
            # No world/action evidence is available or needed for a preflight
            # blocker. It contributes no physical success or compatible identity.
            continue
        if any(key in record for key in ("scenario_id", "scenario_revision", "benchmark_protocol")):
            issues.append("Executed scenario-aware record is missing its physics fingerprint")
            continue
        provenance = record.get("provenance")
        source = provenance.get("source_sha256") if isinstance(provenance, dict) else None
        assets = provenance.get("asset_sha256") if isinstance(provenance, dict) else None
        if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in (source, assets)):
            issues.append("Historical records require complete source and asset SHA-256 fingerprints")
            continue
        signatures.add(("legacy_source", source, assets))
    if len(signatures) > 1:
        issues.append("Recorded physics/scenario configurations differ; incompatible physics cannot be pooled")
    homogeneous = len(signatures) <= 1 and not issues
    basis = next(iter(signatures))[0] if homogeneous and signatures else "not_executed" if homogeneous else "incompatible"
    return {
        "physics_compatibility_basis": basis,
        "physics_configuration_verified": homogeneous and basis == "recorded_physics",
        "homogeneous_physics_configuration": homogeneous,
        "physics_fingerprint_sha256": next(iter(signatures))[1] if homogeneous and basis == "recorded_physics" else None,
        "physics_validation_issues": list(dict.fromkeys(issues)),
    }


def _legacy_protocol(record: dict[str, Any]) -> dict[str, Any]:
    # Compatibility interpretation for the released V0.1 record format only.
    # No legacy file is modified, and these records cannot pool with V0.2.
    return {
        "protocol_revision": "openocto-lab001-legacy-v0.1", "scenario_id": "lab001",
        "scenario_revision": record.get("scene_revision") or "lab001-v0.1",
        "scoring_version": "lab001-stability-v2", "seeds": list(LEGACY_SEEDS),
        "instruction": LEGACY_INSTRUCTION,
        "control_step_budget": record.get("control_step_budget"),
        "physics_timestep_seconds": record.get("physics_timestep_seconds", record.get("physics_dt")),
    }


def recorded_protocol(record: dict[str, Any]) -> dict[str, Any]:
    """Validate an immutable protocol snapshot, or identify a legacy V0.1 row."""
    identity_keys = ("scenario_id", "scenario_revision", "benchmark_protocol")
    if not any(key in record for key in identity_keys):
        return _legacy_protocol(record)
    protocol = record.get("benchmark_protocol")
    if not isinstance(protocol, dict):
        raise ValueError("Scenario-aware records require a benchmark_protocol snapshot")
    required = ("protocol_revision", "scenario_id", "scenario_revision", "scoring_version", "instruction")
    if any(not isinstance(protocol.get(key), str) or not protocol[key].strip() for key in required):
        raise ValueError("Recorded scenario protocol has missing identity or task fields")
    if protocol["protocol_revision"] != "openocto-scenario-v1":
        raise ValueError("Unsupported recorded scenario protocol revision")
    seeds = protocol.get("seeds")
    if (not isinstance(seeds, list) or not seeds
            or any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Recorded scenario protocol requires a nonempty unique integer seed set")
    budget, timestep = protocol.get("control_step_budget"), protocol.get("physics_timestep_seconds")
    if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0:
        raise ValueError("Recorded scenario protocol requires a positive physical-step budget")
    if (not isinstance(timestep, (int, float)) or isinstance(timestep, bool)
            or not math.isfinite(timestep) or timestep <= 0):
        raise ValueError("Recorded scenario protocol requires a positive physical timestep")
    for key in ("scenario_id", "scenario_revision", "scoring_version", "control_step_budget"):
        if record.get(key) != protocol[key]:
            raise ValueError(f"Recorded {key} disagrees with the scenario protocol")
    for key in ("instruction", "task_instruction"):
        if record.get(key) is not None and record[key] != protocol["instruction"]:
            raise ValueError("Recorded instruction disagrees with the fixed scenario protocol")
    for key in ("physics_dt", "physics_timestep_seconds"):
        if record.get(key) is not None and record[key] != timestep:
            raise ValueError("Recorded physical timestep disagrees with the scenario protocol")
    evaluation = record.get("privileged_evaluation")
    if isinstance(evaluation, dict) and evaluation.get("scoring_version") != protocol["scoring_version"]:
        raise ValueError("Independent scoring version disagrees with the scenario protocol")
    return dict(protocol)


def batch_protocol(records: list[dict[str, Any]], expected_protocol: dict[str, Any] | None = None) -> tuple[dict[str, Any], list[str], bool]:
    """Return reporting context plus issues; any issue prohibits pooled scores."""
    declared = None
    if expected_protocol is not None:
        declared = recorded_protocol({**expected_protocol, "benchmark_protocol": expected_protocol})
    protocols, issues = [], []
    for record in records:
        try:
            protocols.append(recorded_protocol(record))
        except ValueError as exc:
            issues.append(str(exc))
    signatures = {json.dumps(protocol, sort_keys=True) for protocol in protocols}
    if len(signatures) > 1:
        issues.append("Scenario, protocol, seed set or budgets differ; legacy and scenario-aware records cannot be pooled")
    if declared is not None and any(protocol != declared for protocol in protocols):
        issues.append("Recorded scenario protocol differs from the requested batch protocol")
    protocol = declared or (protocols[0] if protocols else _legacy_protocol({}))
    homogeneous = bool(records) and len(protocols) == len(records) and len(signatures) == 1 and not issues
    return protocol, list(dict.fromkeys(issues)), homogeneous
