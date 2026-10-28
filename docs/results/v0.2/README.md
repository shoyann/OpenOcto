# OpenOcto V0.2 validation evidence

These are portable, derived exports of separate validation stages recorded on
2026-10-28. The physical runs use scripted RGB-D engineering controllers and
make **no new claim about LLM autonomy or official API benchmark acceptance**.
No model API was called in these V0.2 physical validations. Stages are never
pooled into a single success rate.

[Machine-readable phase index](index.json) · [Published-file hashes](export-manifest.json)
· [Actual reviewed LAB-002 demonstration](../../media/v0.2/README.md)

| Stage | Recorded outcome | Evidence |
| --- | --- | --- |
| LAB-001 before extraction | 10 successes, seeds 1000–1009 | [Summary](pre-migration-lab001/summary.json) |
| LAB-001 after extraction | 10 successes, seeds 1000–1009 | [Summary](post-extraction-lab001/summary.json), [exact comparison](comparisons/lab001-extraction.json) |
| Initial LAB-002 controller | 3 successes, seeds 2000–2002; 4,895 / 4,983 / 4,813 steps | [Summary](initial-lab002-controller/summary.json) |
| Pre-review common runner, LAB-001 | 1 success, seed 1000 | [Summary](pre-review-lab001/summary.json) |
| Pre-review common runner, LAB-002 | 3 successes, seeds 2000–2002 | [Summary](pre-review-lab002/summary.json) |
| Reviewed common runner, LAB-001 | 1 success, seed 1000; 8,318 steps / 41.590 simulated seconds | [Summary](reviewed-lab001/summary.json), [compatibility and final integrity](reviewed-lab001/compatibility-verification.json) |
| Reviewed common runner, LAB-002 | 3 successes, seeds 2000–2002; 4,495 / 4,583 / 4,413 steps | [Summary](reviewed-lab002/summary.json), [compatibility and final integrity](reviewed-lab002/compatibility-verification.json) |
| Fresh tagged V0.1.0 common runner | 1 reference success, seed 1000; 8,318 steps | [Summary](tagged-v01-commonrunner/summary.json), [pre-review comparison](comparisons/commonrunner-pre-review.json), [reviewed comparison](comparisons/commonrunner-reviewed.json) |
| UI smoke before fixes | Intentionally cancelled at 63 steps | [HTTP evidence](ui/pre-fix/summary.json), [cancelled result](ui/pre-fix/cancelled-trial/result.json) |
| UI smoke after fixes | Intentionally cancelled at 30 steps | [HTTP evidence](ui/post-fix/summary.json), [cancelled result](ui/post-fix/cancelled-trial/result.json) |

The initial direct-controller LAB-002 runs include an additional 400-step finish
interval. The common runner stops after independent success at placement; these
stages have different step accounting and remain separate. The reviewed LAB-001
sample is one common-runner trial, not a new ten-seed model benchmark.

## Reviewed trial records

Each trial directory contains its complete published configuration and result,
an evaluator extract, provenance, original artifact hashes and verification
findings. Numerical values and recorded outcomes are unchanged. Only host-local
paths and JSON formatting are normalized.

| Scenario / seed | Configuration | Result and evaluator | Provenance and verification |
| --- | --- | --- | --- |
| LAB-001 / 1000 | [Config](reviewed-lab001/trials/20261028T103449Z-lab001-engineering-1000-5b18e0f2/config.json) | [Result](reviewed-lab001/trials/20261028T103449Z-lab001-engineering-1000-5b18e0f2/result.json), [evaluator](reviewed-lab001/trials/20261028T103449Z-lab001-engineering-1000-5b18e0f2/evaluator.json) | [Provenance](reviewed-lab001/trials/20261028T103449Z-lab001-engineering-1000-5b18e0f2/provenance.json), [verification](reviewed-lab001/trials/20261028T103449Z-lab001-engineering-1000-5b18e0f2/verification.json) |
| LAB-002 / 2000 | [Config](reviewed-lab002/trials/20261028T103723Z-lab002-engineering-2000-7fae44a8/config.json) | [Result](reviewed-lab002/trials/20261028T103723Z-lab002-engineering-2000-7fae44a8/result.json), [evaluator](reviewed-lab002/trials/20261028T103723Z-lab002-engineering-2000-7fae44a8/evaluator.json) | [Provenance](reviewed-lab002/trials/20261028T103723Z-lab002-engineering-2000-7fae44a8/provenance.json), [verification](reviewed-lab002/trials/20261028T103723Z-lab002-engineering-2000-7fae44a8/verification.json) |
| LAB-002 / 2001 | [Config](reviewed-lab002/trials/20261028T103801Z-lab002-engineering-2001-b2ac08cc/config.json) | [Result](reviewed-lab002/trials/20261028T103801Z-lab002-engineering-2001-b2ac08cc/result.json), [evaluator](reviewed-lab002/trials/20261028T103801Z-lab002-engineering-2001-b2ac08cc/evaluator.json) | [Provenance](reviewed-lab002/trials/20261028T103801Z-lab002-engineering-2001-b2ac08cc/provenance.json), [verification](reviewed-lab002/trials/20261028T103801Z-lab002-engineering-2001-b2ac08cc/verification.json) |
| LAB-002 / 2002 | [Config](reviewed-lab002/trials/20261028T103840Z-lab002-engineering-2002-3991ab59/config.json) | [Result](reviewed-lab002/trials/20261028T103840Z-lab002-engineering-2002-3991ab59/result.json), [evaluator](reviewed-lab002/trials/20261028T103840Z-lab002-engineering-2002-3991ab59/evaluator.json) | [Provenance](reviewed-lab002/trials/20261028T103840Z-lab002-engineering-2002-3991ab59/provenance.json), [verification](reviewed-lab002/trials/20261028T103840Z-lab002-engineering-2002-3991ab59/verification.json) |

All four reviewed trials passed manifest/event-chain verification and native
`rerun rrd verify` after process exit. Their final compatibility sidecars confirm
one recorded configuration within each scenario batch, including `viewer=false`.
The original summaries and trial files were not rewritten to add these sidecars.
The source fingerprints in the records are the ones actually used during each
run. Later reporting changes and a final EOF-only whitespace trim do not replace
those fingerprints or imply that a different source tree was executed.

## Regression and preservation findings

The extraction comparison retained exact equality for sampled `qpos`, controls,
simulation timestamps, evaluator results and initial/final PNG bytes across all
ten LAB-001 seeds. The separate tagged V0.1.0 versus reviewed V0.2 common-runner
comparison matched every recorded control-step payload, public observation,
visual tool call, independent evaluation, frame timestamp and PNG byte sequence
for seed 1000 with matched headless settings.

[Viewer diagnostic](diagnostics/viewer-derived-state.json) explains why an older
UI run with `viewer=true` took one additional step. Recomputing derived state
changed the initial camera target and end-effector observation while leaving
`qpos` unchanged and advancing zero control steps. Viewer configuration is now
part of aggregation compatibility; historical UI and headless runs are not
substituted for each other.

[Historical preservation evidence](preservation/v01-historical.json) records that
published V0.1 files remain unchanged and all ten historical external-assistant
trial manifests/event chains still verify. These historical trials are not new
V0.2 runs and are not added to any V0.2 success count.

## UI verification limits

The HTTP checks used actual simulator frames and exercised scene selection,
reset, pause/resume/cancel, and artifact integrity. Post-fix checks also verified
that page/config reloads retain scenario, seed, instruction and budget, and that
successive preview revisions were 2, 3, 4 and 5. The six published PNG previews
are unchanged simulator captures, not browser screenshots:
[pre-fix LAB-001](ui/pre-fix/lab001-preview.png),
[pre-fix LAB-002](ui/pre-fix/lab002-preview.png),
[post-fix LAB-001](ui/post-fix/3-lab001-preview.png),
[post-fix LAB-002](ui/post-fix/4-lab002-preview.png).

Browser DOM/screenshot verification was not completed: Windows Computer Use
stopped before navigation because it could not reliably determine the current
URL for policy enforcement. The intentionally cancelled runs remain `cancelled`
in their exported results and are excluded from task success rates.

## Local automated validation

| Check | Recorded result | Evidence |
| --- | --- | --- |
| Full suite, excluding paid live API test | 147 passed, 1 deselected, 38.89 s | [Summary](validation/full-tests/summary.json), [JUnit XML](validation/full-tests/pytest.xml) |
| CPU suite, excluding rendering and live API tests | 140 passed, 8 deselected, 31.70 s | [Summary](validation/cpu-tests/summary.json), [JUnit XML](validation/cpu-tests/pytest.xml) |
| Ruff | Passed | [Output](validation/ruff.json) |
| Built wheel | 109 files, including 70 asset files; real physics step passed for both scenarios | [Distribution check](validation/wheel/summary.json) |

The CPU suite includes real physical contact dynamics. Seven rendering tests and
one live API test were deselected. Both pytest runs reported the existing
Starlette TestClient deprecation warning. JUnit suite times are retained alongside
terminal durations; deselection counts come from the original command outcomes.
The exported XML omits only host identity and local workspace prefixes. No remote
CI outcome is claimed here.

## Export format and retained raw evidence

JSON exports wrap copied evidence in `record` and describe provenance and any
path transformation in `publication`. Extracted evaluator/provenance records
identify their source field and retain the SHA-256 of the original full result.
Original config, result, manifest, event log and RRD hashes appear in each
common-runner trial's verification file. The manifest lists published-file hashes;
these checks detect edits but do not provide independent cryptographic attestation.

Full local event logs, Inspect logs, PNG frame sequences, NPZ trajectories and
RRD recordings are deliberately omitted from this compact directory. Paths into
`runs/`, `artifacts/` and `evidence/` identify those local sources; they are not
promises that those raw files are included in Git. Selected reviewed video and
images are published separately with their own media provenance.

[Export script](export_evidence.py) reproduces this directory when the retained
local sources are available. It reads and verifies raw evidence, writes only this
new directory, and does not rerun physics, rescore trials or modify historical
records. The final export manifest confirms the original source files still
match their recorded hashes.
