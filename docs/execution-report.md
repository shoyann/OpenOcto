# OpenOcto V0.1 — verified execution report

Date: **2026-10-28**, Asia/Shanghai. Organization: Rozooka Industries.

## Result and scope

The user's revised, no-API workflow is implemented and physically demonstrated:
an **initially context-isolated GPT-6 Astra Codex agent completed 10/10 LAB-001
sorting trials**, seeds 1000–1009. It made **40 actual visual decisions** through
the public bridge. Independent MuJoCo scoring confirmed both vials supported,
upright, stably placed in matching trays with real robot actions and no safety
constraint violations. There were **86,350 physics steps**, **431.75 simulated
seconds**, **zero OpenAI API requests**, and **zero recovery actions** in this batch.

This is an **external assistant evaluation**, not the original Responses API
benchmark. The user explicitly chose this channel and requested a context-free
GPT-6 Astra operator. See `requested-scope.md` for those amendments. The API path
is implemented and tested offline but **not live-verified**; original API-specific
acceptance is not claimed.

The operator was created with `fork_turns="none"`, model override `gpt-6-astra`.
It did not inherit the parent conversation or debugging results. It received
only the task, public protocol and generic coordinate/skill conventions, and
viewed fresh RGB frames before all 40 selections. It could retain its own history
between episodes; contexts were **not reset per seed**. The broad Codex tools
were constrained by instructions and the public-only helper, not by an OS sandbox.
Independent scores were withheld from the operator. Published launch provenance
is in [operator-provenance.json](results/operator-provenance.json); run IDs and
individual results are in [the portable aggregate](results/astra-20261028.json).

## Actual trial results

All trials used MuJoCo **3.3.7**, the same Panda asset, a **0.005 s** timestep,
**20,000-step** budget and final **lab001-stability-v2** scorer. Stability requires
the trailing 0.5-second position excursion below **2 mm** and orientation
excursion below **0.05 rad**, in addition to support height, upright orientation,
matching tray, actual movement and safety constraints.

| Seed | Independent outcome | Decisions | Physics steps | Simulated seconds | Wall seconds |
|---|---|---:|---:|---:|---:|
| 1000 | Success | 4 | 8,327 | 41.635 | 131.990 |
| 1001 | Success | 4 | 9,193 | 45.965 | 149.748 |
| 1002 | Success | 4 | 8,350 | 41.750 | 137.072 |
| 1003 | Success | 4 | 8,303 | 41.515 | 128.989 |
| 1004 | Success | 4 | 9,156 | 45.780 | 135.322 |
| 1005 | Success | 4 | 9,036 | 45.180 | 146.778 |
| 1006 | Success | 4 | 8,312 | 41.560 | 147.907 |
| 1007 | Success | 4 | 9,167 | 45.835 | 447.025 |
| 1008 | Success | 4 | 8,161 | 40.805 | 130.920 |
| 1009 | Success | 4 | 8,345 | 41.725 | 146.541 |

Total wall time through experiment completion: **1,702.292 s**. External decision
waiting: **878.900 s**, including model reasoning, tool and transport turnaround.
Seed 1007 includes a longer 360.751-second external wait. Simulation pauses while
waiting. These are observed session timings, not a controlled performance study.
Final video/report encoding is outside the recorded experiment wall time. Direct
model inference latency and Codex token usage are **unavailable**, not inferred
from waiting time. Zero incremental API cost does not imply zero Codex account
usage or subscription cost.

## Artifacts and integrity

The GitHub release includes [a portable JSON aggregate](results/astra-20261028.json),
[validation summary](results/validation-20261028.json), [audit disclosures](results/README.md)
and [real demo media](media/README.md). These are explicitly labeled exports from
the recorded local experiment, not newly executed trials.

On the original experiment machine, the browsable aggregate is:

`runs/astra-isolated-20261028/external-aggregate.html`

It is served at:

<http://127.0.0.1:8765/artifacts/astra-isolated-20261028/external-aggregate.html>

Every trial has resolved configuration/provenance, JSON result, hash-chained
JSONL events, actual PNGs with simulation timestamps, MP4, native Inspect
actions/frames/transcripts, a Rerun recording and HTML report. Full raw runs are
retained locally under `runs/` and excluded from Git by design. Machine-specific
captures under `evidence/` are also local-only. GitHub contains portable summaries,
source hashes and audit copies under `docs/results/`; the full raw recordings are
not distributed. A fresh clone cannot independently replay or fully re-hash the
historical ten runs. The included MP4 can be viewed directly, and new trials can
be executed and verified locally.

**Disclosed finalization repair:** the first aggregate check correctly rejected
Rerun hash mismatches. Pinned Inspect Robots 0.60.0 flushes the Rerun sink but
retains the global recording stream; Rerun 0.40.0 closes/finalizes the file later,
changing its digest after the original manifest. The OpenOcto adapter now closes
its owned stream before hashing. A subprocess regression demonstrated unchanged
digests after a second real run, another recording initialization, and process
exit; both recordings passed native validation.

For all ten original Astra runs, independent auditing confirmed:

- Every original JSONL event chain remained valid.
- **Every original artifact except `replay.rrd` matched its original digest.**
- All ten finalized Rerun files passed `rerun rrd verify`.
- No score, action, observation, image, transcript or MP4 was rewritten.

Only the Rerun digest in each manifest was reconciled after final stream closure.
Every original manifest is preserved as
`manifest.original-before-rerun-finalization.json`, with old/new hashes and an
explicit `rerun-finalization-audit.json`. The aggregate links these disclosures.
Published audit findings and old/new hashes are in
[results/rerun-audits](results/rerun-audits). Original audit files and the
sequential-run regression evidence remain in local `evidence/`. Current
manifests were verified successfully;
the repair is not hidden or represented as an unchanged original manifest.

## Implemented and tested

| Capability | Evidence |
|---|---|
| Host/dependency verification, real standalone physics | `evidence/milestone0/hardware.json`, `physics-smoke.json` |
| Panda, workbench, two vials/trays, calibrated RGB-D | Real scene renders; geometry/physics tests; Astra runs |
| Deterministic seed layout and swapped left/right positions | Physics reset tests over 1000–1009 |
| Real grasp/place contact and missed-grasp feedback | Physical integration tests and actual model-selected manipulation |
| Independent correct/wrong sorting and stability checks | Physics/scorer tests; final v2 trial records |
| Inspect lifecycle, ActionChunks, approval, exact step budgets | Real 17-step cutoff and post-step-fault tests |
| Recovery beyond two attempts, no-progress guards | Policy recovery tests; no recovery was needed in Astra's ten runs |
| Public/private separation and secret protection | Prompt, bridge, native-log and artifact canary tests |
| Responsive UI, native 3D viewer, pause/resume/cancel/reset | `evidence/ui-verification.json` and screenshots |
| Benchmark/Sandbox separation | Fixed-task restrictions and exploratory-unscored tests |
| External GPT-6 Astra visual operation | Ten independently scored trials; 40 fresh-image decisions |
| JSON/HTML, MP4, native replay, hashes | Verified trial manifests and native Rerun validation |
| Packaged runtime assets and startup | Wheel asset/physics smoke; pinned uv lock and setup scripts |

Final validation: **92 offline tests passed**, **1 paid-API test deselected**,
and Ruff passed. The built wheel contained all 70 Panda asset files and executed
a real physics step when imported from an extracted distribution. Test timestamps and individual cases are in
local `evidence/pytest-results.xml`; lint results are in local
`evidence/ruff-results.txt`. The portable [validation summary](results/validation-20261028.json)
retains counts and source hashes without machine identity.
Live API tests are separately marked and require explicit credentials and
authorization. Protocol smoke tests and deterministic engineering tests are
never included in the external model's ten-trial result.

## Implemented but not live-tested / not executed

- Official OpenAI Responses vision/tool adapter, configurable model and reasoning,
  token/request metering, strict target schemas and recovery: wire/contract tests
  pass, but no authenticated API call was made after the user selected the Codex
  channel. No API-model success rate or inferred token usage is reported.
- Original ten-trial API benchmark: **NOT EXECUTED**. Its preflight records are
  explicitly blocked/unverified, not ten failed model trials.
- Live-model failure recovery was not triggered in this clean ten-seed batch;
  failed grasp physics and multi-attempt recovery are tested separately.

## Engineering evidence and limits

The final scripted RGB-D controller regression separately achieved 10/10 under
the same v2 physical predicate, using 8,551–9,593 steps per trial. It is labeled
engineering-only and excluded from Astra/API results. Earlier tipped placements,
segmentation mistakes, the superseded snapshot-velocity criterion and a cancelled
UI trial remain preserved in `artifacts/` / `runs/`; they were not renamed into
model benchmark outcomes. Carry motion was slowed and the final temporal
stability predicate frozen **before** Astra's ten trials.

Isaac Sim was not installed: this WSL host's approximately 15 GiB RAM allocation
and 12 GiB VRAM are below the documented 32 GB / 16 GB requirements. The selected
MuJoCo backend is genuine. There were no sudo operations, driver changes, paid
cloud resources, model training or object teleportation during execution.

This is a limited clear-workbench experiment with generic known vial dimensions
and downward grasps, not a general clutter-aware robotics planner. RSI, autonomous
failure search, additional industries, fluids and new physics backends are
deferred. A fresh independent model context per seed would be a different future
protocol and must not be silently compared with this session.

## Reproduce

```bash
git clone https://github.com/shoyann/OpenOcto.git
cd OpenOcto
bash scripts/setup.sh
bash scripts/start.sh
```

Use Assistant mode and the public helper as documented in `external-assistant.md`.
To run offline checks:

```bash
uv run --frozen pytest -m 'not live_api'
uv run --frozen ruff check .
```

For a new locally generated trial, run `uv run --frozen openocto verify
runs/<run-id>` or `uv run --frozen openocto replay runs/<run-id>/replay.rrd`.
The historical `scripts/aggregate_astra.py` and `scripts/export_public_evidence.py`
require the original local run list and recordings; they cannot reconstruct those
recordings from the published summary. The generic external aggregation API is
documented in [external-assistant.md](external-assistant.md).

The original source is MIT; the pinned Panda assets retain Apache-2.0 notices.
See `THIRD_PARTY_NOTICES.md`, `environment.md`, `architecture.md` and
`inspect-contracts.md` for license, dependency and integration details.
