# OpenOcto

**A local laboratory for testing how language models control a robot through vision.**

OpenOcto gives a model camera images and a small set of manipulation tools, runs
its choices in contact physics, and independently scores the outcome. The first
environment, **LAB-001**, asks a Franka Panda to place red and blue sample vials
into matching trays.

Built by **Rozooka Industries** on [Inspect Robots](https://github.com/robocurve/inspect-robots),
[MuJoCo](https://mujoco.org/) and [Mink](https://github.com/kevinzakka/mink).

## Watch a real trial

[![GPT-6 Astra completing the LAB-001 sorting task](docs/media/lab001-astra-preview.gif)](docs/media/lab001-astra-demo.mp4)

**[Watch or download the full MP4](docs/media/lab001-astra-demo.mp4)**

The preview and video come from the actual recorded Astra trial with seed 1000.
The GIF preview plays at 2x simulation speed; the full MP4 plays 41.7 seconds
of recorded simulation at its original speed. Model/operator waiting time is
excluded from playback.
See the [execution report](docs/execution-report.md) for the trial results,
timing definitions and artifact audit.

## Verified V0.1 result

| Measurement | Recorded result |
|---|---:|
| Independently scored sorting successes | **10 / 10** |
| Fixed layout seeds | 1000-1009 |
| External visual decisions | **40** |
| Physics control steps | **86,350** |
| Simulated time | 431.75 seconds |
| Application model API requests | **0** |
| Automated validation | **92 tests passed**, 1 live-API test deselected; Ruff passed |

The operator was a GPT-6 Astra Codex agent started **without inherited development
context**. It inspected fresh images and selected targets through the public
assistant bridge. The same agent retained its own history across the ten trials;
the context was not reset for every seed. Its model identity is recorded from
the launch configuration, rather than attested by an API response.

These are external-assistant results for one task, not a general robotics
capability score or a live Responses API benchmark. Zero application API
requests does not imply zero Codex account usage. The API adapter is implemented
and tested offline but **has not been live-verified**.

The [execution report](docs/execution-report.md) also discloses a repaired Rerun
file-finalization issue and the preserved audit records. Scores, actions,
observations and source videos were not rewritten.

## Run locally

The verified setup is **Ubuntu 26.04 in WSL**, Python 3.11, an NVIDIA GPU with
working EGL rendering, and optional WSLg for the native 3D viewer. Other host
configurations have not been validated. Install
[uv](https://docs.astral.sh/uv/getting-started/installation/) first.

```bash
git clone https://github.com/shoyann/OpenOcto.git
cd OpenOcto
bash scripts/setup.sh
bash scripts/start.sh
```

Open **http://127.0.0.1:8765**. Setup installs the locked dependencies and writes
a local hardware diagnostic. The pinned Panda assets are included in the
repository. The server binds to localhost.

| Mode | What runs | Requirements |
|---|---|---|
| **Engineering** | Deterministic controller diagnostic | No model or API key |
| **Assistant** | Visual commands from an external assistant | A connected operator using the public bridge |
| **Benchmark** | Fixed ten-seed sorting evaluation through the API adapter | API credentials and explicit paid-usage opt-in |
| **Sandbox** | An exploratory instruction through the API adapter | API credentials and explicit paid-usage opt-in; no sorting benchmark verdict |

Start with **Engineering** to check rendering and manipulation. **Assistant**
waits for external decisions; selecting it does not launch a model by itself.
The [assistant protocol guide](docs/external-assistant.md) explains how an
operator reads a camera frame and submits a request-bound visual command.
That is the path used for the Astra demonstration.

The dashboard supports start, pause, resume, cancel, reset, live camera frames
and completed-run artifacts. An optional native MuJoCo viewer provides a 3D view.

## How it works

1. The policy receives RGB images, the task instruction, robot state and public
   execution feedback.
2. It selects a normalized image point and bounding box for a `pick` or `place`.
3. Calibrated depth converts that visual selection into a world-space target.
4. Conventional motion skills, Mink IK and MuJoCo actuators execute the movement.
5. Inspect Robots runs the action sequence and calls the independent task scorer.

| Component | Responsibility |
|---|---|
| **Inspect Robots 0.60.0** | Task/scene contracts, evaluation lifecycle, action scheduling, budget enforcement, action bounds checks and native logs |
| **MuJoCo 3.3.7 + Panda assets** | Contact physics, robot dynamics and RGB-D rendering |
| **Mink 0.0.13** | Inverse kinematics for the motion controller |
| **OpenOcto** | LAB-001, visual grounding, manipulation skills, policy adapters, task predicates, dashboard and experiment reports |

The model does not receive object identities, exact object poses, matching-tray
assignments or evaluator success. Objects move through contact and gravity;
only reset initializes their free-body poses. Every executed low-level action
consumes one real MuJoCo step and one Inspect Robots budget unit.

The current skill controller uses a downward-facing gripper and a clear
workstation. New object shapes, clutter, doors, mobile robots and kitchen tasks
require additional control work and validation.

## Commands and validation

```bash
# Inspect the host and run a physical diagnostic
uv run --frozen openocto doctor --output evidence/local-hardware.json
uv run --frozen openocto engineering --seed 1000

# Check and replay one of your completed runs
uv run --frozen openocto verify runs/YOUR_RUN
uv run --frozen openocto replay runs/YOUR_RUN/replay.rrd

# Run tests without paid API calls
uv run --frozen pytest -m 'not live_api'
uv run --frozen ruff check .
```

Each run records configuration and source/asset fingerprints, hash-chained
events, actual camera frames, MP4, a JSON result, an HTML report, and native
Inspect/Rerun recordings. Full generated runs live under `runs/`, which is
excluded from Git. The repository includes selected demonstration media and
documented results.

For the optional API path, see [.env.example](.env.example). Configure
`OPENAI_API_KEY` in the launching environment and explicitly set
`OPENOCTO_ALLOW_PAID_API=true` before running `openocto benchmark` or
`openocto run --mode sandbox --instruction '...'`. Model choice is configurable
with `OPENOCTO_MODEL`. The app does not automatically load dotenv files.
Token and call limits are not a dollar spending cap.

## Documentation

- [Verified execution report](docs/execution-report.md)
- [Published trial results and audit records](docs/results/README.md)
- [Architecture and information boundaries](docs/architecture.md)
- [Inspect Robots integration](docs/inspect-contracts.md)
- [External assistant protocol](docs/external-assistant.md)
- [Physics and manipulation](docs/PHYSICS.md)
- [Tested environment and backend decision](docs/environment.md)

V0.1 contains one tested environment and one robot. Isaac Sim and RoboCasa integration
are future work.

## License

OpenOcto's original code is licensed under [MIT](LICENSE). Upstream packages and
the vendored Panda assets retain their own licenses and attribution. See
[third-party notices](THIRD_PARTY_NOTICES.md).
