# External assistant experiments

The `assistant` mode connects a current Codex conversation to the selected real
scenario's controller without an OpenAI API call. The external model must inspect the RGB
image and choose each target itself. It supplies one high-level action at a time;
the existing RGB-D grounding, Inspect Robots ActionChunk execution, physics step
budget and independent evaluator remain in use.

These runs are **external assistant experiments**, not the official live OpenAI
API benchmark. Their records use `mode: assistant`,
`decision_source: codex-session/external`, and a separate configured
`external_operator_model`. For the isolated operator experiment this label is
`gpt-6-astra`. It records the launch configuration; it is not an API response
attestation. `model_calls` and `http_requests` count API calls and remain zero.
`external_decisions` counts submitted decisions. External waiting time includes
reasoning, tool and transport turnaround; it is not measured model inference
latency. API cost is zero for this path. Codex session token usage is unavailable
to the experiment runner.

`wall_seconds` is sampled when simulation/model execution and resource shutdown
have completed, before final MP4 encoding and HTML/report generation. It includes
external waiting and operator pauses, but excludes that final export work. The
dashboard may remain busy during export; this does not add physics steps or alter
the stored timing. Historical records retain their original measured values.

The recorded Astra operator was created with `fork_turns="none"`: no parent
conversation was inherited. One initially isolated agent then operated all ten
episodes and could retain its own new history between them. This is not a fresh
context per seed or an OS-level tool sandbox. The exact launch and restrictions
are in [operator provenance](results/operator-provenance.json) and
[scope decisions](requested-scope.md). The published
[ten-trial summary](results/astra-20261028.json) retains the measured outcomes;
original per-run recordings and local audit files are not bundled with the source.

## Launch and public operator console

Start the local server with the documented application workflow, then use the
public-only helper from the project root on Linux or WSL:

```bash
cd openocto
# Set this label only when the actual external operator is GPT-6 Astra.
.venv/bin/python operator_tools/bridge_client.py start --scenario lab001 --seed 1000 --operator-model gpt-6-astra
.venv/bin/python operator_tools/bridge_client.py observe --wait 30
```

The helper prints an allowlisted observation and saves the genuine camera PNG
under `~/.cache/openocto/operator` by default. Set `OPENOCTO_OPERATOR_DIR`
to choose another output directory. `local_frame` gives the absolute PNG path;
on WSL, `windows_frame` also gives a UNC path using the current distro name.
The `--operator-model` option records a declared label and does not launch or
select a model. Omit it when the operator model is unspecified. The operator
must actually view the saved image. It must not read simulator source, result files, dashboard
status, evaluator data, reports or other trial results when choosing actions.
For an isolated evaluation, provide the model only the task and this public
protocol in a fresh conversation context. No object coordinates or classification
answers should be supplied by the orchestrator.

For a dashboard on another local port, put `--port 8769` before `start`,
`observe`, or `act`. The helper always connects to `127.0.0.1`. V0.3 independent
trials must each use a fresh operator context; the historical ten-trial context
described above is not reused for new independent measurements.

The scenario supplies its standard instruction and supported capabilities.
LAB-001 retains “Identify the red and blue sample vials and place each into the
tray matching its color” and seeds 1000–1009. LAB-002 uses block relocation and
seeds 2000–2002; select it with `start --scenario lab002`. LAB-003 adds relational
sorting with seeds 3000–3003; use the instruction and capabilities returned by
its public observation. Start the next trial only after the public
observation reports `active: false`. A separate evaluator can read scores after
execution; scores are never returned to the operator observation endpoint.

`act` accepts `--request-id`, `--operation` and `--explanation`. `pick` and `place`
also require `--bbox LEFT TOP RIGHT BOTTOM` and `--point X Y`, chosen from the
current image. Coordinates are normalized to `[0,1]`, with the origin at the top
left. The selected point must lie within the box. Pick a vial by its visible cap;
place by a visible flat interior point in the intended tray. This describes the
generic geometric interface and does not choose the object, destination or order.

The built-in scenarios offer `pick`, `place`, `observe`, `status` and `finish`.
The public snapshot advertises each capability's name, operation, argument needs
and guidance. A new conforming scenario can advertise different names without
changing the operator helper or generic policy. `finish`
requests a budgeted physical settling period and final independent evaluation;
it does not declare success. After a failed action, read a fresh observation and
choose a recovery action. The helper performs no segmentation, classification,
target selection, planning or hidden-state lookup.

## HTTP contract

The server binds to `127.0.0.1:8765`. Cross-origin control requests are rejected.

| Endpoint | Contract |
|---|---|
| `POST /api/start` | `{"mode":"assistant","seed":1000,"viewer":false,"external_operator_model":"gpt-6-astra"}`. The helper discards the dashboard-oriented response and reads the public observation. |
| `GET /api/observation` | `active`, `request_id`, `awaiting_decision`, phase, scenario ID/revision, instruction, public capabilities/guidance, image dimensions/hash, public robot state and feedback, physics budget and external decision count. No score, labels, object transforms or evaluator state. |
| `GET observation.frame_url` | The actual PNG for the pending request. Its URL contains the request ID; stale frame requests return HTTP 409. `image.sha256` is the hash of raw RGB bytes, not of the encoded PNG. |
| `POST /api/action` | Current `request_id`, `operation`, concise `explanation`, and `target: {bbox:[l,t,r,b], point:[x,y]}` for pick/place. Returns only `accepted` and `request_id`. |

Only one command is accepted for an outstanding observation. Duplicate, stale or
nonactive requests return HTTP 409. Invalid JSON/schema returns HTTP 422. A
recoverable grounding or manipulation error produces public feedback and a new
request ID. `awaiting_decision: false` means execution is in progress; wait for a
fresh decision request. Cancellation remains available through the dashboard.

The `/api/assistant/observation` and `/api/assistant/action` paths are aliases.
The general `/api/status` endpoint is for the human dashboard and may include
final evaluator results. It must not be used by an experiment's external policy.

## Independent aggregate report

After the operator has finished, save the exact finalized trial directory paths
as a JSON array in `runs/external-run-dirs.json`. Do not include engineering
tests, protocol smoke tests, other model operators or official API trials.
Generate the external report independently:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from openocto.reporting import aggregate_external_runs

paths = json.loads(Path("runs/external-run-dirs.json").read_text())
summary = aggregate_external_runs(paths, "runs/external-batch")
print(json.dumps({key: summary[key] for key in
    ("status", "recorded_trials", "scored_trials", "successes",
     "complete_external_batch", "official_api_benchmark")}, indent=2))
PY
```

Outputs are `external-aggregate.json` and `external-aggregate.html`. Under the
default run directory, the HTML is available at
`http://127.0.0.1:8765/artifacts/external-batch/external-aggregate.html`.
The report
checks artifact hashes, exact seed coverage, duplicate seeds, the operator label,
backend/version, robot/assets, task and physical configuration, a matching
nonempty independent scoring version, and zero API
calls. It preserves trial outcomes and totals actual decisions, waiting time,
control steps, simulation time and wall time. Incompatible runs are not pooled;
missing, corrupt, cancelled and technical outcomes remain distinct. Source
fingerprints are retained per trial, including any reporting-only changes made
during the experiment.

The existing `aggregate_runs` function continues to exclude all assistant runs
from the official API benchmark. Even ten external successes do not establish
the original live-API V0.1 acceptance criteria.
