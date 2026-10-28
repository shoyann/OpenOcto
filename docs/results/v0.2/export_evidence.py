"""Reproduce the portable V0.2 evidence export from locally retained raw evidence.

Only this new publication directory is written. No simulation is rerun and no
historical result, event, manifest or summary is changed.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
DEST = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from openocto.reporting import verify_run  # noqa: E402

EXPORTS = []
PHASES = []


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_path(path):
    return str(Path(path).resolve().relative_to(ROOT))


def portable(value):
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item) for item in value]
    if isinstance(value, str):
        value = value.replace(str(ROOT) + "/", "")
        # Tagged baseline checkout is outside the current workspace. Keep its
        # role and suffix, but omit machine account and temporary checkout name.
        value = re.sub(r"/home/[^/]+/codex-projects/openocto-v01-physics-baseline-[^/]+/",
                       "[local-v0.1-baseline-checkout]/", value)
        return value
    return value


def write(relative, value):
    path = DEST / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def export(source, relative, *, field=None, note=None):
    source = ROOT / source
    original = json.loads(source.read_text(encoding="utf-8"))
    value = original if field is None else original[field]
    publication = {
        "kind": "derived_portable_export", "original_source_path": source_path(source),
        "original_file_sha256": digest(source), "source_field": field,
        "transformations": ["JSON formatting normalized; host-local workspace path prefix removed where present",
                            "External tagged-baseline checkout path anonymized where present"],
        "numerical_values_and_recorded_outcomes_changed": False,
        "raw_recordings_in_repository": False,
    }
    if note:
        publication["note"] = note
    path = write(relative, {"publication": publication, "record": portable(value)})
    EXPORTS.append({"path": relative, "sha256": digest(path), **publication})
    return value


def outcome_rows(records):
    return [{"seed": r.get("seed"), "status": r.get("status"),
             "success": r.get("success", (r.get("evaluation") or {}).get("success")),
             "control_steps": r.get("control_steps", (r.get("evaluation") or {}).get("control_steps")),
             "simulated_seconds": r.get("simulated_seconds", (r.get("evaluation") or {}).get("simulated_seconds"))}
            for r in records]


def add_phase(identifier, title, summary, records, *, classification="scripted_engineering_NOT_MODEL_AUTONOMY", note="", extra=None):
    rows = outcome_rows(records)
    PHASES.append({"id": identifier, "title": title, "classification": classification,
                   "summary": summary, "attempts": len(rows),
                   "outcome_counts": dict(Counter(row["status"] for row in rows)),
                   "successes": sum(row["success"] is True for row in rows),
                   "official_api_benchmark": False, "pooled_with_other_phases": False,
                   "trials": rows, "note": note, **(extra or {})})


def export_trial(run_dir, destination, *, recorded_verification=None, require_snapshot=False):
    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    verification = verify_run(run_dir)
    result = export(source_path(run_dir / "result.json"), destination + "/result.json")
    export(source_path(run_dir / "config.json"), destination + "/config.json")
    if require_snapshot:
        assert result.get("scenario", {}).get("capabilities")
        assert result["scenario"]["requirements"] and result["scenario"]["safety_constraints"]
    if "privileged_evaluation" in result:
        export(source_path(run_dir / "result.json"), destination + "/evaluator.json", field="privileged_evaluation")
    if "provenance" in result:
        export(source_path(run_dir / "result.json"), destination + "/provenance.json", field="provenance")
    original_hashes = {name: digest(run_dir / name) for name in ("config.json", "result.json", "manifest.json", "events.jsonl")}
    if (run_dir / "replay.rrd").is_file():
        original_hashes["replay.rrd"] = digest(run_dir / "replay.rrd")
    write(destination + "/verification.json", {
        "kind": "read_only_publication_verification", "original_run_path": source_path(run_dir),
        "original_artifact_sha256": original_hashes, "verify_run_at_export": verification,
        "recorded_verification": portable(recorded_verification),
        "full_recordings": "Retained locally; events, PNG frame sequence, RRD, NPZ and videos are not copied here.",
        "integrity_note": "SHA-256 and event-chain checks detect changes; they are not an independent cryptographic attestation.",
    })
    return result


def export_common_batch(source, destination, title, *, reviewed=False):
    summary = export(source + "/summary.json", destination + "/summary.json")
    sidecar_path = ROOT / source / "compatibility-verification.json"
    sidecar = None
    if sidecar_path.exists():
        sidecar = export(source + "/compatibility-verification.json", destination + "/compatibility-verification.json")
    checks = {row["run_id"]: row for row in (sidecar or {}).get("checks", [])}
    records = []
    for row in summary["results"]:
        run_dir = row["result"]["run_dir"]
        run_id = Path(run_dir).name
        records.append(export_trial(run_dir, destination + "/trials/" + run_id,
                                    require_snapshot=reviewed,
                                    recorded_verification={
                                        "batch_integrity": row.get("integrity_after_batch"),
                                        "batch_native_rrd": row.get("rerun_verification"),
                                        "post_process_sidecar": checks.get(run_id),
                                    }))
    add_phase(destination, title, destination + "/summary.json", records,
              note="Reviewed trial snapshot and final compatibility sidecar are preserved separately." if reviewed else "Pre-review artifacts are retained; do not treat them as a substitute for reviewed snapshots.",
              extra={"original_source_fingerprints": sorted({r["provenance"]["source_sha256"] for r in records}),
                     "source_fingerprints_note": "Actual run fingerprints retained, even if later reporting or whitespace edits changed the final source tree."})


def export_controller(source, destination, title):
    summary = export(source + "/aggregate.json", destination + "/summary.json")
    records = summary if isinstance(summary, list) else summary["results"]
    for record in records:
        seed = record["seed"]
        path = f"{source}/{seed}/result.json"
        export(path, f"{destination}/trials/{seed}/result.json")
        if "evaluation" in record:
            export(path, f"{destination}/trials/{seed}/evaluator.json", field="evaluation")
    add_phase(destination, title, destination + "/summary.json", records,
              note="Direct RGB-D engineering controller stage, separate from the common runner. Its control-step accounting is retained without adjustment.")


def export_pytest(source, destination, deselected, reported_seconds, command):
    source = ROOT / source
    tree = ET.parse(source)
    suite = tree.getroot().find("testsuite")
    assert suite is not None
    metadata = {key: int(suite.attrib[key]) for key in ("tests", "failures", "errors", "skipped")}
    metadata.update(passed=metadata["tests"] - metadata["failures"] - metadata["errors"] - metadata["skipped"],
                    deselected=deselected, pytest_reported_seconds=reported_seconds,
                    junit_suite_seconds=float(suite.attrib["time"]), reproduction_command=command,
                    warning="Existing StarletteDeprecationWarning for httpx TestClient",
                    deselection_note="Deselection count and terminal duration come from the recorded command outcome; JUnit XML does not encode deselection count.")
    for element in tree.iter():
        element.attrib.pop("hostname", None)
        for key, value in element.attrib.items():
            element.attrib[key] = portable(value)
        if element.text:
            element.text = portable(element.text)
    path = DEST / destination / "pytest.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    write(destination + "/summary.json", {"publication": {
        "kind": "derived_validation_summary", "original_source_path": source_path(source),
        "original_file_sha256": digest(source), "portable_xml_sha256": digest(path),
        "transformations": ["Removed JUnit hostname; normalized any host-local workspace prefixes"],
    }, "record": metadata})
    EXPORTS.append({"path": str(path.relative_to(DEST)), "sha256": digest(path), "original_source_path": source_path(source), "original_file_sha256": digest(source)})
    add_phase(destination, "Full test suite" if deselected == 1 else "CPU test suite", destination + "/summary.json", [],
              classification="automated_tests", extra={"test_results": metadata})


def main():
    export_controller("artifacts/v02-pre-migration-lab001", "pre-migration-lab001", "LAB-001 before extraction")
    export_controller("artifacts/v02-post-extraction-lab001", "post-extraction-lab001", "LAB-001 after extraction")
    export_controller("artifacts/v02-lab002-controller-attempt-01", "initial-lab002-controller", "Initial LAB-002 controller")
    for reviewed in (False, True):
        suffix = "-reviewed" if reviewed else ""
        stage = "reviewed" if reviewed else "pre-review"
        for scenario in ("lab001", "lab002"):
            export_common_batch(f"runs/v02-validation-{scenario}-20261028{suffix}", f"{stage}-{scenario}",
                                f"{stage.title()} {scenario.upper()} common-runner batch", reviewed=reviewed)
    baseline = export("artifacts/v02-commonrunner-v01-baseline/summary.json", "tagged-v01-commonrunner/summary.json")
    baseline_record = export_trial(baseline["result"]["run_dir"], "tagged-v01-commonrunner/trial",
                                   recorded_verification={"original_summary_integrity": baseline["integrity"]})
    add_phase("tagged-v01-commonrunner", "Fresh tagged V0.1 common-runner reference", "tagged-v01-commonrunner/summary.json", [baseline_record],
              note="Fresh v0.1.0 checkout, viewer=false. Kept separate from historical viewer=true UI evidence and all V0.2 trials.")
    for source, destination in (
        ("artifacts/v02-lab001-extraction-comparison.json", "comparisons/lab001-extraction.json"),
        ("artifacts/v02-commonrunner-regression-comparison.json", "comparisons/commonrunner-pre-review.json"),
        ("artifacts/v02-commonrunner-regression-reviewed-comparison.json", "comparisons/commonrunner-reviewed.json"),
        ("artifacts/v02-viewer-derived-state-diagnostic.json", "diagnostics/viewer-derived-state.json"),
        ("evidence/v02-legacy-preservation.json", "preservation/v01-historical.json"),
        ("artifacts/v02-distribution-reviewed/evidence/distribution-check.json", "validation/wheel/summary.json"),
    ):
        value = export(source, destination)
        add_phase(destination.removesuffix(".json"), destination.removesuffix(".json"), destination, [],
                  classification="diagnostic_or_preservation_or_distribution_check", extra={"finding": value})
    for stage, source in (("pre-fix", "evidence/v02-ui/http-verification.json"),
                          ("post-fix", "evidence/v02-ui/post-fix/http-verification.json")):
        smoke = export(source, f"ui/{stage}/summary.json")
        for preview in smoke["previews"]:
            frame_source = ROOT / Path(source).parent / preview["frame"]
            frame_export = DEST / "ui" / stage / preview["frame"]
            frame_export.write_bytes(frame_source.read_bytes())
            EXPORTS.append({"path": str(frame_export.relative_to(DEST)), "sha256": digest(frame_export),
                            "original_source_path": source_path(frame_source), "original_file_sha256": digest(frame_source),
                            "kind": "unchanged_actual_simulator_frame", "transformation": "None; exact PNG bytes"})
        result = smoke.get("controls", smoke.get("next_start"))
        record = export_trial(result["run_dir"], f"ui/{stage}/cancelled-trial",
                              recorded_verification=result.get("artifact_integrity"))
        add_phase(f"ui/{stage}", f"{stage.title()} UI HTTP smoke", f"ui/{stage}/summary.json", [record],
                  classification="intentionally_cancelled_engineering_UI_smoke",
                  note="Actual HTTP checks and simulator frames. No browser DOM/screenshot verification; Windows Computer Use stopped on URL-policy detection. Excluded from task success rates.")
    export_pytest("evidence/v02-final-reviewed-pytest.xml", "validation/full-tests", 1, 38.89,
                  "MUJOCO_GL=egl RERUN_ANALYTICS_ENABLED=false OPENOCTO_ALLOW_PAID_API=false OPENOCTO_RUN_LIVE_TESTS=0 uv run --frozen pytest -q -m 'not live_api' --junitxml=evidence/v02-final-reviewed-pytest.xml")
    export_pytest("evidence/v02-final-cpu-pytest.xml", "validation/cpu-tests", 8, 31.70,
                  "MUJOCO_GL=egl RERUN_ANALYTICS_ENABLED=false OPENOCTO_ALLOW_PAID_API=false OPENOCTO_RUN_LIVE_TESTS=0 uv run --frozen pytest -q -m 'not live_api and not rendering' --junitxml=evidence/v02-final-cpu-pytest.xml")
    lint = subprocess.run([str(ROOT / ".venv/bin/ruff"), "check", "openocto", "tests", "scripts"],
                          cwd=ROOT, text=True, capture_output=True, check=False)
    write("validation/ruff.json", {"kind": "read_only_publication_check", "command": "ruff check openocto tests scripts",
                                   "exit_code": lint.returncode, "output": portable(lint.stdout + lint.stderr)})
    assert lint.returncode == 0
    add_phase("validation/ruff", "Ruff check", "validation/ruff.json", [],
              classification="static_analysis", extra={"exit_code": lint.returncode})
    write("index.json", {
        "schema": "openocto-v02-portable-evidence-index-v1",
        "classification": "derived_exports_of_separate_engineering_validation_phases",
        "date": "2026-10-28", "new_model_autonomy_claim": False, "official_api_benchmark": False,
        "cross_phase_success_total": None,
        "disclosure": "Stages are never pooled. All V0.2 physical trials here are scripted engineering. UI cancellations are retained and are not task failures or successful acceptance runs. Original raw recordings remain local. Exports do not rerun or rescore trials.",
        "remote_ci": "Not included; no remote CI outcome is inferred from local checks.",
        "phases": PHASES, "source_exports": EXPORTS,
    })
    files = sorted(path for path in DEST.rglob("*") if path.is_file() and path.name != "export-manifest.json")
    for path in files:
        if path.suffix in {".json", ".xml"}:
            text = path.read_text(encoding="utf-8")
            assert "/home/yann/" not in text and "C:\\Users\\" not in text, path
    for target in re.findall(r"\]\(([^)]+)\)", (DEST / "README.md").read_text(encoding="utf-8")):
        assert (DEST / target).exists(), target
    for destination, expected in (("reviewed-lab001", 1), ("reviewed-lab002", 3)):
        reviewed = list((DEST / destination / "trials").glob("*/result.json"))
        assert len(reviewed) == expected
        for path in reviewed:
            record = json.loads(path.read_text(encoding="utf-8"))["record"]
            assert record["mode"] == "engineering" and record["model_calls"] == 0
            assert record["viewer"] is False and record["status"] == "success"
            assert record["privileged_evaluation"]["success"] is True
    assert all(digest(ROOT / item["original_source_path"]) == item["original_file_sha256"] for item in EXPORTS)
    write("export-manifest.json", {"kind": "derived_publication_file_hashes", "files": {
        str(path.relative_to(DEST)): digest(path) for path in files},
        "original_raw_sources_unchanged": all(digest(ROOT / item["original_source_path"]) == item["original_file_sha256"] for item in EXPORTS),
    })
    print(json.dumps({"directory": str(DEST.relative_to(ROOT)), "files": len(files) + 1,
                      "phases": len(PHASES), "bytes": sum(path.stat().st_size for path in DEST.rglob("*") if path.is_file())}))


if __name__ == "__main__":
    main()
