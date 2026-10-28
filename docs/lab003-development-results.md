# LAB-003 development validation

Validated on 2026-10-28 in WSL Ubuntu. This is engineering/reference evidence, not LLM performance and not the later clean-install acceptance run.

The design was committed before code as `8ed1a25`. Implementation followed the geometry, layout bounds, thresholds, and four-seed protocol in [lab003-design.md](lab003-design.md) without physical configuration adjustments or retries.

## Full common-runner experiments

Each experiment used real MuJoCo contact through the shared Inspect Robots runner, the existing Panda controller, rendered RGB-D targets, independent scoring, video, and native Rerun recording. No paid API calls were made.

All six complete experiment directories are retained under:

`runs/v0.3-development/lab003-design1/`

| Seed | Experiment | Outcome | Physical steps | Directory |
| --- | --- | --- | --- | --- |
| 3000 | RGB-D engineering reference, attempt 1 | Success | 8,574 | `20261028T130428Z-lab003-engineering-3000-8530a822` |
| 3001 | RGB-D engineering reference, attempt 1 | Success | 9,386 | `20261028T130629Z-lab003-engineering-3001-9b585468` |
| 3002 | RGB-D engineering reference, attempt 1 | Success | 8,530 | `20261028T130801Z-lab003-engineering-3002-afc99023` |
| 3003 | RGB-D engineering reference, attempt 1 | Success | 9,401 | `20261028T130939Z-lab003-engineering-3003-41de5f04` |
| 3000 | Deliberately swapped destination assignment, attempt 1 | Expected task failure | 9,880 | `20261028T130838Z-lab003-engineering-3000-a04014b8` |
| 3000 | Tracked negative-script reproduction check | Expected task failure | 9,880 | `20261028T131411Z-lab003-engineering-3000-02ea50b7` |

Every directory includes `result.json`, `config.json`, event chain, artifact manifest, saved frames, `video.mp4`, `replay.rrd`, Inspect log, and HTML report. All six artifact manifests passed `verify_run`, all native RRD recordings finalized, and all six recorded unchanged physical configuration during execution.

The recorded physics fingerprint was identical for all six:

`4bf2ace22d4f9c7c42b347ad7ebe01bb228ee5c745f575fe68ea213a35586234`

The negative experiment is explicitly labeled `INTENTIONAL NEGATIVE` and `NOT-GPT`. Its policy chose the wrong destination through the rendered RGB-D frame; it did not teleport an object or alter physics/scoring. Both red blocks were genuinely grasped, relocated, released, and stable, with no safety violation and no green disturbance. Both failed the assigned-pad footprint and support-contact predicates. The recorded final positions show each red on the other pad.

For the four successful runs, green's maximum trajectory displacement was approximately 0.000000215 m, and its orientation excursion was zero. Initial imagery was visually inspected: both red blocks, the green reference, and both destinations are visible and separate.

## Automated checks

- CPU physics/scorer/fingerprint tests: **18 passed**, 4 rendering tests excluded, 17.58 seconds.
- Rendered RGB-D reference tests: **4 passed**, one for every frozen seed, 247.08 seconds.
- Focused Ruff checks: passed.

CPU coverage includes deterministic and balanced layouts, constant seed-independent physics fingerprints, actual two-block contact sorting, incomplete-task rejection, real swapped-target failure, and physically lifting and returning green while preserving its disturbance history. Explicitly labeled scorer fault injections independently exercise footprint, support height, support contact, release, bilateral grasp, stability, and safety predicates. Additional tests cover invalid-control rejection before integration, the public information boundary, altered friction/dimensions/controller/protected tolerance/helper implementation, and reporting-only edits.

Test logs are retained alongside the experiment directories as `cpu-tests-attempt1.log` and `rendering-tests-attempt1.log`. The retained `reference_remaining.py` and `negative_swapped_pads.py` scripts explain the development experiments. These logs and scripts are development evidence; no failure was removed or hidden.

## Remaining acceptance

Clean-wheel installation and independent visual-agent evaluation are separate acceptance steps. The engineering reference does not establish that an LLM can solve this task. A fresh-context visual agent must receive only the public task instruction, rendered image, and common action/status interface.

## Reproducing the intentional failure

From the repository root with the installed project environment:

```bash
MUJOCO_GL=egl .venv/bin/python scripts/lab003_negative_trial.py \
  --seed 3000 --output-dir runs/lab003-intentional-negative
```

The tracked script changes only the engineering policy's destination selection. It still chooses actual visible pad pixels, grounds them through the current RGB-D frame, and executes the unchanged shared controller and independent evaluator. Every invocation creates a new run directory. Exit status 0 means the intended failure was demonstrated with both red blocks grasped, released, stable and safe, while both occupied the wrong destination; an unrelated failure returns nonzero.

The tracked negative script was additionally executed once after being added. It produced the retained reproduction-check row above, returned exit status 0 for the intended failure, and passed artifact verification. This is an additional deliberate negative experiment, not a retry of a failed reference.
