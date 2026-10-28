"""Verify and summarize this user-authorized external evaluation; no model calls."""
import json
from pathlib import Path
import shutil

from openocto.reporting import aggregate_external_runs

root = Path(__file__).resolve().parents[1]
selected = []
for file in (root / "runs").glob("*/result.json"):
    result = json.loads(file.read_text())
    if result.get("mode") == "assistant" and result.get("external_operator_model") == "gpt-6-astra":
        selected.append((result["seed"], file.parent, result))
selected.sort(key=lambda item: item[0])
assert [item[0] for item in selected] == list(range(1000, 1010)), "Require exactly one finalized trial per fixed seed; never cherry-pick duplicate runs"
directories = [str(item[1]) for item in selected]
(root / "evidence").mkdir(parents=True, exist_ok=True)
(root / "evidence/external-run-dirs.json").write_text(json.dumps(directories, indent=2) + "\n")
destination = root / "runs/astra-isolated-20261028"
summary = aggregate_external_runs(directories, destination)
shutil.copyfile(destination / "external-aggregate.json", root / "evidence/astra-external-aggregate.json")
print(json.dumps({key: summary[key] for key in ("status", "recorded_trials", "executed_trials", "scored_trials", "successes", "complete_external_batch", "scoring_version", "zero_api_calls_verified", "totals", "validation_issues")}, indent=2))
print(json.dumps([{key: result.get(key) for key in ("seed", "status", "control_steps", "simulated_seconds", "wall_seconds", "external_waiting_seconds", "external_decisions", "recovery_actions")} for _, _, result in selected], indent=2))
