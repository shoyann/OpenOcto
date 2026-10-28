<p align="center">
  <img src="docs/assets/openocto-icon.png" width="160" height="160" alt="OpenOcto icon">
</p>

<h1 align="center">OpenOcto</h1>

<p align="center"><strong>Watch language models turn vision into robot actions.</strong></p>

<p align="center">
  A local robotics workbench with a simulated Franka Panda arm,<br>
  real contact physics, and independent task scoring.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/workbench.md">Workbench guide</a> ·
  <a href="docs/external-assistant.md">Connect an agent</a> ·
  <a href="docs/external-scenarios.md">Build a scenario</a>
</p>

<p align="center">
  <a href="docs/media/v0.3/lab003-astra-3000.mp4">
    <img src="docs/media/v0.3/lab003-astra-3000-2x.gif" width="680" alt="A GPT-6 Astra external operator directs the Panda to sort two red blocks while leaving the green reference block undisturbed.">
  </a>
</p>

<p align="center">
  <strong>Two identical blocks. Different destinations. One protected reference.</strong><br>
  Actual LAB-003 recording with a GPT-6 Astra external operator, shown at 2× simulation speed.<br>
  <a href="docs/media/v0.3/lab003-astra-3000.mp4">Watch the full video</a> ·
  <a href="docs/media/v0.3/lab003-astra-3000.rrd">Download the native replay</a> ·
  <a href="docs/media/v0.3/README.md">Recording provenance</a>
</p>

OpenOcto gives an agent camera observations and a small set of manipulation
tools. Its decisions run through a physical controller; a separate evaluator
checks the result. Use it to explore visual robot control, develop tasks, and
compare experiments with inspectable evidence. No physical robot is required.

The demo is an **external-assistant experiment**, separate from the official API
benchmark. The model label comes from its launch configuration. Playback omits
operator waiting time; the MP4 follows simulation time.

## Quick start

The tested setup is **Ubuntu 26.04 in WSL, Python 3.11, and an NVIDIA GPU with
working EGL rendering**. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
first. See the [environment guide](docs/environment.md) for setup details;
other host configurations have not been validated.

```bash
git clone https://github.com/shoyann/OpenOcto.git
cd OpenOcto
bash scripts/setup.sh
bash scripts/start.sh
```

Open **[localhost:8765](http://127.0.0.1:8765)**, select a scenario, leave the run
type on **Engineering**, and click **Start trial**. This checks rendering and
manipulation without a model or API key. Setup installs the locked dependencies;
the Panda assets are included in the repository.

## The workbench

![The OpenOcto workbench showing a completed LAB-003 external-assistant experiment](docs/media/v0.3/workbench-verified.jpg)

- **Watch a run.** Follow actual camera frames, actions and measured counters.
  Pause, resume, cancel or reset from the dashboard.
- **Inspect the outcome.** Check artifact integrity and outcome consistency
  separately, then open the original configuration, report, video or replay.
- **Compare experiments.** Select two to four trials side by side. Incompatible
  physical configurations retain their individual results instead of a pooled score.
- **Add your own task.** Install a scenario package and enable it explicitly,
  using the same runner, recording and inspection workflow.

The optional native MuJoCo viewer provides a 3D view and requires a desktop
environment, such as WSLg. [Explore the workbench →](docs/workbench.md)

## Choose a task

| Scenario | Challenge | Recording |
|---|---|---|
| **Sample sorting** · `lab001` | Place red and blue vials into their matching trays | [External agent demo](docs/media/lab001-astra-demo.mp4) |
| **Block relocation** · `lab002` | Pick up a block and leave it stable on a destination pad | [Engineering reference](docs/media/v0.2/lab002-engineering-demo.mp4) |
| **Relational sorting** · `lab003` | Place the red block initially nearest green on blue, and the other on yellow; keep green undisturbed | [External agent demo](docs/media/v0.3/lab003-astra-3000.mp4) |

Each scenario defines its instruction, capabilities, fixed seeds, physical-step
budget and independent scorer. [Scenario reference →](docs/scenarios.md)

## Choose who controls the robot

| Mode | Controller | Best for |
|---|---|---|
| **Engineering** | Deterministic reference policy | Checking the scene and manipulation controller; no model required |
| **Assistant** | An external visual agent using the public bridge | Trying an agent without application model API calls |
| **Benchmark** | The configured GPT API policy | Running a scenario's fixed-seed evaluation protocol |
| **Sandbox** | The configured GPT API policy | Exploring a custom instruction without a benchmark verdict |

**Assistant** waits for an operator; selecting it does not launch a model.
Follow the [agent connection guide](docs/external-assistant.md) to read camera
frames and submit visual commands. External-agent results are kept separate
from official API benchmarks, and the app does not measure Codex account usage.

API modes require credentials in the launching environment and explicit
`OPENOCTO_ALLOW_PAID_API=true` authorization. See [.env.example](.env.example);
dotenv files are not loaded automatically. The API adapter is tested offline
but **has not been live-verified**. Token and call limits are not a dollar cap.

## From pixels to motion

The agent selects a point and bounding box in the camera image. Calibrated depth
maps that selection into a world-space target, and conventional manipulation
skills execute it through Mink inverse kinematics and MuJoCo actuators.
Inspect Robots manages the action sequence, budgets and evaluation lifecycle.

The policy sees the task, RGB observations and public robot feedback. Hidden
object identities, exact object poses and evaluator results stay outside its
observations. Objects move through contact and gravity; recorded success is
checked independently of what the agent says.

The current controller supports a **Franka Panda with a downward-facing gripper
on a clear tabletop**. Clutter, articulated objects, mobile robots and kitchen
tasks require further control work and validation.
[Architecture and information boundaries →](docs/architecture.md)

## Build a scenario

An external Python package can provide a `ScenarioSpec` through the
`openocto.scenarios` entry-point group. The
[standalone relocation example](examples/external_scenario/README.md) owns its
world, parameters and scorer, and doubles as a starter project.

```bash
uv pip install --python .venv/bin/python ./examples/external_scenario
uv run --frozen openocto --plugin openocto-example-relocation:relocation \
  engineering --scenario external-relocation
```

Plugins load only when explicitly enabled and run as trusted Python code.
Recorded physics fingerprints cover the scene, controller and scorer so
incompatible runs cannot silently share a result.
[Package contract and preflight →](docs/external-scenarios.md)

## Documentation

| I want to… | Start here |
|---|---|
| Run, inspect, compare or replay an experiment | [Workbench guide](docs/workbench.md) |
| Connect an external agent | [Public assistant protocol](docs/external-assistant.md) |
| Create a physical task | [Scenario contract](docs/scenarios.md) · [Package starter](docs/external-scenarios.md) |
| Understand the implementation | [Architecture](docs/architecture.md) · [Inspect Robots integration](docs/inspect-contracts.md) · [Physics](docs/PHYSICS.md) |
| Understand result compatibility | [Physics fingerprints](docs/physics-fingerprints.md) |
| Check the published experiments | [Execution report](docs/v0.3-execution-report.md) · [Evidence index](docs/results/v0.3/README.md) |

<details>
<summary>Developer commands</summary>

```bash
# Discover tasks and run a controller diagnostic
uv run --frozen openocto scenarios
uv run --frozen openocto engineering --scenario lab003 --seed 3000

# Verify and replay a completed run
uv run --frozen openocto verify runs/YOUR_RUN
uv run --frozen openocto replay runs/YOUR_RUN/replay.rrd

# CPU tests without rendering or paid API calls
MUJOCO_GL=disable uv run --frozen pytest -m 'not live_api and not rendering'
uv run --frozen ruff check .
```

Complete runs live under `runs/` and are excluded from Git. They include
configuration, hash-chained events, actual frames, results, reports and recordings.
The repository publishes selected media and clearly labeled partial evidence exports.

</details>

<details>
<summary>Experiment reports and historical evidence</summary>

Engineering diagnostics, external-assistant trials and official API benchmarks
are reported separately. Results on these fixed layouts do not establish general
robotics reliability. Original experiment records retain their measured values.

- **Relational sorting, external packages and workbench acceptance:**
  [V0.3 report](docs/v0.3-execution-report.md) · [Evidence](docs/results/v0.3/README.md)
- **Scenario foundation and block relocation:**
  [V0.2 report](docs/v0.2-execution-report.md) · [Evidence](docs/results/v0.2/README.md)
- **Initial visual-agent sample sorting experiments:**
  [V0.1 report](docs/execution-report.md) · [Evidence](docs/results/README.md)

</details>

## Built with

Built by **Rozooka Industries**, using [Inspect Robots](https://github.com/robocurve/inspect-robots)
for evaluation, [MuJoCo](https://mujoco.org/) for simulation,
[Mink](https://github.com/kevinzakka/mink) for inverse kinematics, and the
MuJoCo Menagerie Franka Panda assets.

OpenOcto's original code is [MIT licensed](LICENSE). Upstream packages and
vendored assets retain their own licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).
