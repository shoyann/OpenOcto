# Recorded physics compatibility

PR #1 review identified a compatibility hole: comparing a declared scene revision
and an asset hash did not detect edits to scene geometry, friction, controller
parameters or the independent scorer. The whole-source hash was recorded but
excluded from pooling because it also changes when reports are edited.

New runs capture `physics_fingerprint` from the loaded embodiment before trial
execution. It contains a versioned schema, a canonical SHA-256 and the resolved
configuration used to compute it. The same snapshot is saved in `config.json`,
`result.json` and a hash-chained configuration event. The fingerprint is an
artifact for validation; it is not supplied to model observations or tools.

## What the Panda snapshot covers

- The actual compiled MuJoCo model, serialized by the pinned backend and hashed.
  This covers resolved geometry, sizes, friction, masses, inertia, contact
  parameters, solver options, joints, actuators and compiled meshes. Readable
  model parameters accompany the digest.
- Actual grasp profile, action bounds and controller settings, including the
  loaded controller implementation.
- The loaded independent evaluation implementation and its scenario constants.
- Explicit physical execution/grounding/scoring implementation dependencies and
  relevant runtime package versions.
- Scenario ID, scenario revision and scoring version, in addition to these
  measured components.

Reporting/UI modules and the aggregate whole-source fingerprint are outside this
physical identity. The whole-source and asset fingerprints remain recorded for
provenance. Editing a report does not change the physical identity. Editing a
physical dependency can conservatively make runs incompatible even if the edit
turns out not to affect a particular trajectory.

The compiled model excludes `MjData`: seeded trial poses, contact history, elapsed
time and executed actions do not change the fingerprint. The reset implementation
and its distribution parameters remain covered. A configured physics change,
including a changed loaded `geom_size` or `geom_friction` under the same declared
scenario revision, produces a different identity.

The current contract assumes static physical configuration during a trial. The
runner rechecks it before independent scoring and during finalization, including
after Inspect's reset. A mismatch yields a technical abort with no task verdict;
the initial fingerprint and final digest are both retained. This is not a
continuous detector for transient parameter changes that are later restored.
Scenarios that vary physical parameters during a trial will need an explicit
versioned schedule and a stronger validation contract before comparable pooling.

## Validation and aggregation

Artifact verification checks the schema, canonical payload/digest relationship,
agreement between config and result snapshots, and the final digest when the
record claims its physical configuration stayed unchanged. A valid file manifest
alone cannot make an internally inconsistent physics snapshot valid.

Both official API and external-assistant aggregation use the same compatibility
gate. They compare the validated recorded physical identities, require the final
configuration check, and reject conflicting declared scenario identities. The
existing checks for model, mode, instructions, seeds, budgets, viewer, assets and
scoring version still apply. Incompatible inputs do not produce a pooled success
count or rate. The engineering validation helper uses the same gate.

The checks read the recorded snapshot. They never reconstruct an old experiment
using today's registry or physics constants. Hashes detect accidental corruption
and configuration differences; they are not a cryptographic attestation against
someone who can rewrite every artifact and recompute all hashes.

## Historical records

Published LAB-001 V0.1 files and earlier V0.2 validation evidence remain unchanged.
No current fingerprint is backfilled into an old run.

For original V0.1 records that have no scenario-aware metadata, historical
grouping requires identical complete source and asset SHA-256 fingerprints. It
is labeled `legacy_source`, with `physics_configuration_verified=false`.
This conservative fallback may reject historical runs whose only difference was
a reporting edit; the absent physical snapshot cannot establish that distinction.
Legacy and newly fingerprinted runs cannot be pooled.

The ten original Astra run manifests/event chains still verify and all 22
published V0.1 result/media/report files match the `v0.1.0` tag. Their recorded
whole-source hashes differ, so the new conservative gate refuses a fresh pooled
summary of those runs. Their original published aggregate is preserved byte for
byte; this restriction does not rewrite that historical experiment.

Earlier scenario-aware V0.2 runs without a physical snapshot remain readable
historical evidence, but cannot establish new compatible pooled results. Their
already published summaries are not overwritten or reinterpreted.

## Adding a scenario

Supply `physics_configuration_factory` alongside the scenario factories and
evaluator. The callback receives the real embodiment and returns nonempty
`world`, `controller`, `scorer`, `implementation` and `runtime` dictionaries.
The contract adds `scenario` and seals the canonical fingerprint. Each backend
must cover its actual loaded configuration and explicitly list its implementation
dependencies; the Panda callback is not an automatic dependency tracker for other
robots. A missing snapshot provider fails before actions execute.

Test equivalent seeds/configurations, actual geometry and friction changes,
controller/scorer changes, reporting-only edits, malformed or mismatched recorded
snapshots, and changes across reset/execution. Interface-only fixtures must remain
clearly labeled nonphysical and must not be presented as robot evidence.

## Review verification

The revised implementation passed **171 offline tests** (one live API test
deselected, 32.90 s) and **164 CPU tests** (seven rendering tests and the live API
test deselected). Ruff passed. The existing Starlette/httpx deprecation
warning remains. No paid API calls were made.

Regression tests mutate actual non-rendering MuJoCo block friction and dimensions
under the same declared scenario ID/revision, then verify rejection by both
official and external aggregation. Additional cases cover controller/scorer
changes, equivalent seeds and steps, reporting-only changes, malformed digests,
config/result disagreement, missing snapshots and runtime configuration drift.
The third interface fixture still runs through the generic runner and policies.

A fresh real LAB-002 engineering run with the new recording path succeeded at
4,495 control steps / 22.475 simulated seconds. Its initial and final physical
digests match, and its complete manifest, event chain and native Rerun recording
verify. The [review validation record](results/pr1-physics-compatibility.json)
includes its recorded fingerprint and original artifact hashes. This is a scripted
engineering check, not a model trial or a new fixed-seed benchmark batch.
