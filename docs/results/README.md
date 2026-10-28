# Recorded LAB-001 results

These files document the 2026-10-28 experiment: **10/10 independently scored
successes**, 40 external visual decisions, 86,350 real MuJoCo steps, 431.75
simulated seconds and no OpenAI API requests. The operator was launched as
GPT-6 Astra without inherited development conversation, then retained its own
history across the ten trials. This is an external Codex-session experiment;
the standalone API benchmark remains unverified.

- [Portable aggregate and all ten trial rows](astra-20261028.json)
- [Operator launch provenance](operator-provenance.json)
- [Historical test, lint and distribution validation](validation-20261028.json)
- [Fresh-directory publication validation](release-validation.json)
- [Full execution report](../execution-report.md)
- [Real demonstration and playback provenance](../media/README.md)

## What is published

The aggregate is a derived export of the recorded local summary. Per-trial
scores, step counts, timing, configuration fingerprints and source artifact
hashes are retained. Host-local absolute paths and links to unavailable local
HTML reports are omitted. Each transformed document identifies the export and
retains the hash of its source. `scripts/export_public_evidence.py` produces the
exports when run on the original experiment checkout.

The full recordings, per-step JSONL logs, PNG sequences, native Inspect files and
Rerun recordings remain local under `runs/`. They are not bundled in this
repository. The public summary documents the result, but does not supply enough
data to independently replay or fully verify the original ten experiments.
Fresh experiments can produce their own complete logs and integrity manifests.

## Rerun finalization disclosure

After the ten trials, artifact checks detected a Rerun file-lifetime issue:
the stream footer was written after manifest hashing. Every other original
artifact still matched its original hash, and every original event chain
remained valid. The finalized Rerun files passed native validation. No task
result, model action, frame, transcript or MP4 was rewritten.

The stream lifetime was fixed, then only the Rerun digest was reconciled in
each original manifest. Original manifests were retained locally. The
[ten audit copies](rerun-audits) preserve the findings and old/new file hashes;
only the host-specific `run_dir` was made relative, with that transformation
and the original audit hash recorded explicitly. The aggregate links each
corresponding audit.

The historical source fingerprints refer to the code used during the experiment.
Publication documentation and the portable operator helper were refined later;
publishing these summaries does not claim the historical code hash equals the
release checkout's current hash.
