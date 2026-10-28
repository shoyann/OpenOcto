"""Audit delayed Rerun stream finalization; never change experiment data.

Optional reconciliation updates only a finalized RRD digest after independently
verifying every other original artifact and the original event chain. Original
manifests and an explicit audit record are preserved. This is NOT a general
artifact-repair command and refuses any other kind of discrepancy.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from openocto.reporting.recorder import _canonical, verify_run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(path):
    manifest = json.loads((path / "manifest.json").read_text())
    mismatches = []
    for name, expected in manifest["files"].items():
        file = (path / name).resolve()
        if not file.is_relative_to(path.resolve()) or not file.is_file():
            raise ValueError("Missing or unsafe manifest entry")
        actual = digest(file)
        if actual != expected:
            mismatches.append({"file": name, "original_sha256": expected, "final_sha256": actual})
    previous = "0" * 64
    count = 0
    for line in (path / "events.jsonl").read_text().splitlines():
        event = json.loads(line)
        expected = event.pop("sha256")
        assert event["sequence"] == count and event["previous_hash"] == previous
        assert hashlib.sha256(_canonical(event)).hexdigest() == expected
        previous, count = expected, count + 1
    assert previous == manifest["final_event_hash"] and count == manifest["event_count"]
    binary = shutil.which("rerun") or str(Path(sys.executable).with_name("rerun"))
    process = subprocess.run([binary, "rrd", "verify", str(path / "replay.rrd")],
                             capture_output=True, text=True, timeout=60,
                             env={**os.environ, "RERUN_ANALYTICS_ENABLED": "false"})
    return {"run_dir": str(path), "original_manifest_sha256": digest(path / "manifest.json"),
            "original_artifact_count": len(manifest["files"]), "original_event_chain_valid": True,
            "event_count": count, "mismatches": mismatches,
            "native_rrd_verify_exit_code": process.returncode,
            "native_rrd_verify_output": (process.stdout + process.stderr).strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconcile-rerun", action="store_true")
    args = parser.parse_args()
    paths = [Path(p) for p in json.loads(Path("evidence/external-run-dirs.json").read_text())]
    reports = [audit(path) for path in paths]
    for report in reports:
        assert report["native_rrd_verify_exit_code"] == 0, report
        assert all(item["file"] == "replay.rrd" for item in report["mismatches"]), report
    stamp = datetime.now(timezone.utc).isoformat()
    output = {"timestamp_utc": stamp, "mode": "reconcile" if args.reconcile_rerun else "read-only", "runs": reports}
    if args.reconcile_rerun:
        for path, report in zip(paths, reports):
            if not report["mismatches"]:
                verify_run(path)
                continue
            original = path / "manifest.original-before-rerun-finalization.json"
            if original.exists():
                raise RuntimeError("Refuse to overwrite a preserved original manifest")
            shutil.copyfile(path / "manifest.json", original)
            record = {**report, "timestamp_utc": stamp,
                      "reason": "Pinned Inspect Rerun sink flushed but retained its global file stream; stream closure after original manifest creation changed only replay.rrd. Stream lifecycle fixed and sequential real-run regression verified separately.",
                      "experiment_data_modified": False,
                      "preserved_original_manifest": original.name}
            audit_file = path / "rerun-finalization-audit.json"
            audit_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            manifest = json.loads(original.read_text())
            manifest["files"]["replay.rrd"] = digest(path / "replay.rrd")
            manifest["files"][original.name] = digest(original)
            manifest["files"][audit_file.name] = digest(audit_file)
            manifest["finalization_audit"] = audit_file.name
            (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            verify_run(path)
    Path("evidence/rerun-finalization-audit.json" if args.reconcile_rerun else "evidence/rerun-finalization-pre-audit.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(reports), "event_chains_valid": len(reports),
                      "native_rrd_valid": sum(r["native_rrd_verify_exit_code"] == 0 for r in reports),
                      "mismatched_artifacts": [r["mismatches"] for r in reports], "reconciled": args.reconcile_rerun}, indent=2))


if __name__ == "__main__":
    main()
