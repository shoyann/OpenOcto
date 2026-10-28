"""Export a portable, explicitly derived summary without modifying raw trials."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs" / "results"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name: str, value: dict) -> None:
    (DEST / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    source = ROOT / "evidence" / "astra-external-aggregate.json"
    summary = json.loads(source.read_text(encoding="utf-8"))
    if not summary.get("complete_external_batch") or summary.get("validation_issues"):
        raise ValueError("Only a validated complete external batch can be exported")
    summary["publication"] = {
        "kind": "derived_portable_summary",
        "source_aggregate_sha256": digest(source),
        "transformations": [
            "Removed host-local artifact paths and unavailable local report links",
            "Repointed reconciliation references to portable audit copies; original audit hashes retained",
        ],
        "raw_recordings_in_repository": False,
        "note": "Summary values are copied from recorded evidence; this export does not rerun or rescore trials.",
    }
    original_reconciliations = summary.pop("integrity_reconciliations")
    audits = DEST / "rerun-audits"
    audits.mkdir(exist_ok=True)
    for trial in summary["trials"]:
        run_dir = Path(trial.pop("artifact_path"))
        trial.pop("report", None)
        trial.pop("finalization_audit", None)
        audit_source = run_dir / "rerun-finalization-audit.json"
        audit_name = f"rerun-audits/{trial['run_id']}.json"
        audit = json.loads(audit_source.read_text(encoding="utf-8"))
        audit["run_dir"] = f"runs/{trial['run_id']}"
        audit["publication"] = {
            "kind": "derived_portable_audit",
            "source_audit_sha256": digest(audit_source),
            "transformation": "Replaced the host-local absolute run_dir with a repository-relative path; audit findings and artifact hashes unchanged.",
        }
        write(audit_name, audit)
        trial["finalization_audit"] = audit_name
        trial["original_finalization_audit_sha256"] = digest(audit_source)
        trial["published_finalization_audit_sha256"] = digest(DEST / audit_name)
        trial["result_sha256"] = digest(run_dir / "result.json")
        trial["current_manifest_sha256"] = digest(run_dir / "manifest.json")
    summary["integrity_reconciliations"] = [
        {"run_id": item["run_id"], "seed": item["seed"],
         "audit": f"rerun-audits/{item['run_id']}.json"}
        for item in original_reconciliations
    ]
    write("astra-20261028.json", summary)
    provenance = ROOT / "evidence" / "astra-operator-provenance.json"
    (DEST / "operator-provenance.json").write_bytes(provenance.read_bytes())
    suite = ET.parse(ROOT / "evidence" / "pytest-results.xml").getroot().find("testsuite")
    if suite is None:
        raise ValueError("Missing recorded pytest suite")
    write("validation-20261028.json", {
        "kind": "derived_validation_summary",
        "source_pytest_xml_sha256": digest(ROOT / "evidence" / "pytest-results.xml"),
        "tests": int(suite.attrib["tests"]),
        "failures": int(suite.attrib["failures"]),
        "errors": int(suite.attrib["errors"]),
        "skipped": int(suite.attrib["skipped"]),
        "seconds": float(suite.attrib["time"]),
        "paid_api_test_deselected": 1,
        "ruff_output": (ROOT / "evidence" / "ruff-results.txt").read_text().strip(),
        "distribution": json.loads((ROOT / "evidence" / "distribution-check.json").read_text()),
        "note": "Historical validation recorded before publication-only edits; host identity and local filesystem paths omitted.",
    })
    print(json.dumps({"export": str(DEST), "trials": len(summary["trials"]), "audits": len(original_reconciliations)}))


if __name__ == "__main__":
    main()
