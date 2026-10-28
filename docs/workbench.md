# Local robotics workbench

Run `openocto serve --scenario lab001`, then open `http://127.0.0.1:8765`.
The dashboard stays local to the machine and uses the existing common runner.
It does not store a separate database or change recorded experiments.

## Select and run a scenario

The scenario selector shows the registered scene's description, robot, backend,
revision, physics budget and timestep. Expand its requirements to see the public
capabilities, safety constraints and fixed benchmark seeds. Loaded external
scenarios also display their plugin provenance. Installing a plugin does not
enable it: select it explicitly with the CLI's `--plugin DIST:ENTRYPOINT` option
or `OPENOCTO_PLUGINS` before starting the server. See
[external scenarios](external-scenarios.md) for the installation contract.

Selecting a scenario renders an actual preview using its world factory. A
renderer error appears in the action notes; an old frame is not reused as the
new scene. Seed changes take effect when starting or resetting a trial.

Available run types follow the scenario contract:

- **Engineering** runs the scenario's deterministic policy. It is available
  only when that policy exists and does not establish model autonomy.
- **External assistant** starts a bridge and waits for an external operator.
  The page does not start a chat model. The operator reads `/api/observation`,
  views the associated frame, and submits one decision to `/api/action`.
  The optional model label is a launch declaration, not API attestation.
  Independent outcomes stay outside the official API benchmark.
- **Benchmark** uses the scenario's fixed instruction and seeds with the
  configured live API policy. Selecting this mode is not evidence that a live
  trial or a complete official batch occurred.
- **Sandbox** allows an exploratory instruction and has no official benchmark
  score.

The dashboard cannot enable paid execution or accept a credential. API modes
record a blocked preflight unless the local environment has both a credential
and explicit paid-execution authorization. Engineering and external-assistant
runs make no OpenAI API calls.

The camera shows actual simulator frames. Control-step, simulated-time, wall-time
and API-call counters come from runtime events. Pause, resume and cancel operate
at runtime checkpoints; an in-flight API request can take up to its configured
timeout. Reset is unavailable while a trial runs. The native MuJoCo viewer
requires a desktop environment.

## Inspect a recorded result

The records table is a lightweight index of recorded claims, explicitly marked
**unchecked**. It includes nested runs and derived batch reports. Malformed JSON
is shown as invalid instead of silently disappearing.

Choose **Inspect / verify** on an individual trial. The workbench verifies the
existing manifest, required result/config/event coverage, event chain and
recorded physics fingerprints. Verification runs on demand, avoiding repeated
video hashing on every dashboard poll. The view separates artifact integrity,
outcome consistency, physical compatibility and benchmark classification.

The details API exposes `verification` for artifact integrity and
`outcome_verification` for semantic consistency. A scored success requires
`status="success"`, `success=true` and `privileged_evaluation.success=true`;
scored task failures require both success fields to be `false`. These checks
compare recorded claims, without rerunning or modifying the physical evaluator.
The same outcome validator is used by aggregation.

Missing or contradictory evaluator data produces `unverified_outcome`, even
when every file hash is valid. The interface shows the original `recorded_success`
separately and withholds `independent_success`. Interrupted, blocked, technical
and exploratory outcomes have no task verdict; an unfinished physical evaluation
may remain visible in the original record. If artifact integrity fails, outcome
consistency is not checked. Historical records remain readable and unchanged;
missing evidence is never backfilled or treated as verified success.

The detail view shows the independent outcome, termination reason, scenario,
seed, decision source, measured counters and provenance. It links to the original
report, configuration, result, manifest, event log and available Inspect logs.
An available recorded video can play in the page. Artifact links indicate whether
that file is covered by the verified manifest; extra files are not implicitly
verified by another file's success.

An RRD link downloads the native recording. The view also gives an exact shell
command, for example:

```bash
openocto replay /absolute/path/to/the/run/replay.rrd
```

Run that command from the same WSL environment with its desktop available.
The page does not launch a subprocess or claim that a native viewer opened.
Opening a recording and validating its format are separate from validating the
experiment's manifest.

Original V0.1 LAB-001 records remain readable. Their physical compatibility is
explicitly identified as the historical exact-source/asset fallback, not a
measured physics snapshot. No fingerprint is backfilled into historical files.

## Compare without changing evidence

Select two to four individual trials and choose **Compare selected**. Each
record is verified again. Columns remain visible when pooling is refused, so
different scenarios or modes can still be examined without implying a shared
success rate.

Official API and external-assistant comparisons call the existing aggregation
functions and their recorded protocol, physics, controller, scorer, execution
and operator compatibility gates. Their derived report output is confined to
a temporary directory and discarded. Engineering comparisons share the same
read-only compatibility function as `scripts/validate_scenarios.py`.

Different mode families are never pooled. Sandbox runs have no pooled benchmark
score. Missing, corrupt or incompatible evidence cannot produce mixed success
counts or rates. A compatible subset still does not establish completion of the
recorded fixed-seed batch; the existing aggregation result decides completeness.
Blocked, cancelled, safety-aborted and infrastructure outcomes are displayed
separately from independently scored task outcomes. An unscored run is not counted
as a task failure; engineering success counts do not imply a failure percentage.
Reporting-only source changes are allowed when the recorded physical snapshot
and execution configuration remain compatible.

The workbench does not repair manifests, regenerate reports inside experiments,
rewrite raw files, run model calls, or reconstruct historical worlds during
inspection or comparison.

## Local HTTP contract

`GET /api/run?run_key=<relative-run-directory>` returns verification, physical
compatibility, classification, recorded config/result, original artifact URLs,
per-artifact verification coverage and an optional replay command. The run key
is relative to the configured output directory; hidden paths, traversal and
symlink escapes are rejected.

`POST /api/compare` accepts `{"run_keys":["run-a","run-b"]}` with two to four
distinct keys. It returns the inspected columns, `pooling_allowed`, validation
issues and the existing mode-specific summary when applicable. Invalid evidence
stays visible with an explicit verification failure.

These operator-only routes are separate from `/api/observation`. Privileged
evaluation, result inspection and comparison are never added to the external
agent's observation response. Existing loopback host and same-origin control
protections apply.

## Acceptance evidence

Focused tests in `tests/test_workbench.py` exercise manifest tampering and
coverage, path escapes, read-only behavior, mode gating, historical records and
rejected physical changes under unchanged scenario revisions. Existing physical
fingerprint tests also mutate the real MuJoCo friction and dimensions before
checking aggregation rejection.

HTTP tests do not establish browser acceptance. A browser walkthrough should
separately record scenario selection and genuine preview; a real engineering
start, pause/resume, cancel and reset; a completed result with report/video and
replay command; and compatible and incompatible selections. Native desktop
viewer availability must be reported separately from downloading an RRD.
