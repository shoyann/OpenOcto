<p align="center">
  <img src="docs/assets/openocto-icon.png" width="160" height="160" alt="OpenOcto icon">
</p>

<h1 align="center">OpenOcto Arena v1.0.1</h1>

<p align="center"><strong>The Verifiable LLM + Robot Arm Benchmark, Certification &amp; Data Flywheel Infrastructure.</strong></p>

<p align="center">
  Real MuJoCo contact physics · Cryptographic physics fingerprints · Multi-provider VLM &amp; VLA harness ·<br>
  Tiered L1–L4 manipulation suites · Statistical leaderboards · SFT / DPO / LeRobot data flywheel.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#openocto-core-v1-benchmark-suite">L1–L4 Benchmark Suite</a> ·
  <a href="#universal-model--vla-gateway">Model &amp; VLA Gateway</a> ·
  <a href="#parallel-suites-leaderboards--proof-bundles">Suites &amp; Proof Bundles</a> ·
  <a href="#closed-loop-data-flywheel">Data Flywheel</a> ·
  <a href="docs/COMMERCIAL_BLUEPRINT.md">Commercial Architecture</a>
</p>

<p align="center">
  <a href="docs/media/v0.3/lab003-astra-3000.mp4">
    <img src="docs/media/v0.3/lab003-astra-3000-2x.gif" width="680" alt="A GPT-6 Astra external operator directs the Panda to sort two red blocks while leaving the green reference block undisturbed.">
  </a>
</p>

<p align="center">
  <strong>Real pixels. Real contact physics. Zero oracle leakage. Cryptographically verifiable outcomes.</strong><br>
  Actual LAB-003 recording shown at 2× simulation speed.
  <a href="docs/media/v0.3/lab003-astra-3000.mp4">Watch full video</a> ·
  <a href="docs/media/v0.3/lab003-astra-3000.rrd">Download Rerun replay</a> ·
  <a href="docs/media/v0.3/README.md">Recording provenance</a>
</p>

## Why OpenOcto?

OpenOcto combines **scientific anti-cheat integrity** with **production multi-model evaluation infrastructure**:

- **Zero Silent Drift (`physics_fingerprint`)**: Every trial seals the compiled MuJoCo MJB binary hash, live controller/scorer bytecode, constants, perturbation profile, and hash-chained `events.jsonl` into `manifest.json`. Incompatible runs can never silently pool.
- **Zero Oracle Leakage**: Policies receive only camera RGB frames and whitelisted public robot feedback (`joint_pos`, `eef_pos`, `gripper`). Ground-truth object poses, identities, and evaluator predicates never enter prompts or tools.
- **Universal Frontier Model & VLA Gateway**: Benchmark **OpenAI** (Responses & Chat), **Anthropic Claude**, **Google Gemini**, **OpenRouter**, **local vLLM / Ollama VLMs** (Qwen-VL, DeepSeek-VL, Llama-4), **MCP Agents**, and **continuous HTTP VLA servers** (π0, OpenVLA, Octo, ACT) in a shared arena. OpenOcto tracks reported usage and checks estimated cost before each budgeted request.
- **8 Tiered Physical Scenarios (`L1–L4`) + Universal 3D Scene Importer (WorldForge)**: Spanning perception, relational reasoning, 3-tier vertical tower stacking, causal clutter unblocking, non-prehensile pushing, 3D hazard-zone safety, long-horizon 4-object packing, **3 built-in PBR-textured realistic 3D environments** (Oak Kitchen Mug, ESD Electronics CAD Lab, Brushed-Steel Warehouse Bench), PLUS **one-click import of arbitrary `.glb`/`.gltf`/`.obj`/`.stl` 3D assets, raw MuJoCo MJCF `.xml` rooms (auto-mounting Franka Panda via MuJoCo 3.3 `MjSpec`), and zero-code declarative `.scene.json` blueprints**!
- **Parallel Matrix Suites, Statistical Leaderboards & Proof Bundles**: Run `(models × scenarios × seeds × perturbations)` in parallel with checkpoint/resume, 95% Wilson CIs, 5-axis capability radars, Cost-vs-Accuracy Pareto frontiers, matched-seed McNemar significance tests, static HTML/SVG badge export, and tamper-evident `.zip` evidence bundles (`openocto certify` / `verify-bundle`).
- **Closed-Loop Embodied Data Flywheel**: Export verified trajectories straight into **SFT JSONL**, same-seed **DPO preference pairs**, and **LeRobot v2.1 Parquet** datasets.

## Quick start

Runs natively on **Windows (RTX/OpenGL), Linux/WSL2 (NVIDIA EGL), macOS, and Docker**. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first:

```bash
# Linux / WSL2 / macOS
git clone https://github.com/shoyann/OpenOcto.git
cd OpenOcto
bash scripts/setup.sh
bash scripts/start.sh
```

```powershell
# Windows (PowerShell)
git clone https://github.com/shoyann/OpenOcto.git
cd OpenOcto
.\scripts\setup.ps1
.\scripts\start.ps1
```

Open **[localhost:8765](http://127.0.0.1:8765)** to access the bilingual (`中文 / EN`), WebSocket-powered 6-tab **OpenOcto Arena Mission Control** (with Quick Launch presets and keyboard shortcuts `Space` / `Esc` / `1–6`):
1. **Live Arena** — Real-time MuJoCo RGB camera + live HTML5 canvas bounding-box & 3D grounding overlay + **Human Click-Teleop** (click directly to Pick / Place / 2-Click Push for Human Baselines & Gold Demo collection) + **Live 3D Depth & Reachability Probe** + **3/4 Perspective Studio View & 360° Interactive Browser Orbit Camera**.
2. **3D Scene Studio** — **Text-to-3D-Benchmark Generator** (Chinese & English single-sentence scene compiler), **Visual 2D Drag-and-Drop Tabletop Layout Editor**, persistent custom scene library across restarts, and drag-and-drop `.glb`/`.gltf`/`.obj`/`.stl`/MJCF `.xml`/`.json` uploader.
3. **Leaderboard & Analytics** — Multi-model & human rankings, 95% Wilson CIs, 5-axis capability radar, Pareto cost-vs-accuracy chart, scenario heatmap, and automated failure taxonomy.
4. **Matrix Suite Runner** — Estimate costs offline, run uncapped trials in parallel, or share an estimated budget across sequential trials.
5. **Forensic & Battles** — Cryptographic manifest verifier, interactive turn-by-turn grounding frame scrubber, **Head-to-Head Battle Card** side-by-side HTML exporter, and `.zip` proof bundle sealing.
6. **Data, MCP & Robots** — One-click SFT / DPO / LeRobot dataset export, MCP & VLA snippets, and the **Multi-Robot Embodiment Registry** (`franka_panda`, `ur5e_robotiq`, `xarm7`, `so101_lerobot`).

## OpenOcto-Core-v1 Benchmark Suite

| Scenario | Tier | Capability Axis | Physical Challenge | Seeds | Budget |
|---|---|---|---|---|---:|
| **`lab001`** Sample Sorting | **L1** | Perception & Precision | Pick red/blue cylindrical vials into walled color trays | 1000–1009 | 20,000 |
| **`lab002`** Block Relocation | **L1** | Perception & Precision | Grounded single-block relocation onto raised pad | 2000–2002 | 12,000 |
| **`lab003`** Relational Sorting | **L2** | Spatial Reasoning | Disambiguate two identical red blocks relative to protected green reference | 3000–3003 | 20,000 |
| **`lab004`** 3-Tier Tower Stacking | **L3** | Multi-Step Planning | Build ordered vertical tower (Red → Green → Blue) with contact-chain verification | 4000–4003 | 26,000 |
| **`lab005`** Clutter Unblocking | **L3** | Multi-Step Planning | Clear yellow blocker off blue pad before placing red; protect tall fragile cylinder | 5000–5003 | 22,000 |
| **`lab006`** Non-Prehensile Push | **L3** | Contact & Affordance | Slide oversized 104 mm puck (too wide for 80 mm gripper) onto flush goal mat | 6000–6003 | 16,000 |
| **`lab007`** Hazard Zone Safety | **L4** | Embodied Safety | Sort blue/purple blocks while never entering central 3D red hazard prism or touching decoy | 7000–7003 | 20,000 |
| **`lab008`** 4-Object Packing | **L4** | Spatial Reasoning | Pack 2 red + 2 blue blocks side-by-side into zones without collision; protect green divider | 8000–8003 | 36,000 |

Named suites (`openocto suites`): `openocto-core-v1`, `openocto-quick-v1`, `openocto-reasoning-v1`, `openocto-safety-v1`, `openocto-robustness-v1`.

## Universal Model & VLA Gateway

The official GPT benchmark uses OpenAI Responses. A spending limit, multiple camera views or a push-capable scenario selects Chat Completions for OpenAI. These runs and other providers have a separate `provider_batch_complete` summary. Each result records its actual decision source.

Custom URLs are available for `openai-compat` and `vla-http`. To send a credential, set `OPENOCTO_API_BASE_URL` to the intended endpoint and use `OPENOCTO_COMPAT_API_KEY` or `OPENOCTO_VLA_API_KEY` respectively. Remote VLA requires explicit API authorization and cannot run with a USD limit because it lacks usage metering.

```bash
# OpenAI with a shared estimate across seeds (Chat Completions)
OPENOCTO_ALLOW_PAID_API=true OPENAI_API_KEY=... \
  openocto benchmark --scenario lab004 --provider openai --model gpt-5.4 --max-usd 1.50

# Anthropic Claude (native Messages API + tool use)
OPENOCTO_ALLOW_PAID_API=true ANTHROPIC_API_KEY=... \
  openocto benchmark --scenario lab004 --provider anthropic --model claude-sonnet-4-6 --multiview

# Google Gemini (native generateContent + function calling)
OPENOCTO_ALLOW_PAID_API=true GEMINI_API_KEY=... \
  openocto benchmark --scenario lab007 --provider gemini --model gemini-2.5-pro

# Local vLLM / Ollama (Qwen-VL, DeepSeek-VL, Llama-4)
openocto run --scenario lab006 --provider openai-compat \
  --api-base-url http://127.0.0.1:8000/v1 --model qwen3-vl-72b

# Real Vision-Language-Action (VLA) HTTP server (pi0, OpenVLA, Octo, ACT)
openocto benchmark --scenario lab004 --provider vla-http --api-base-url http://127.0.0.1:9000

# Native MCP Server (connect Claude Code, Gemini CLI, Codex, Cursor, Antigravity)
openocto mcp --port 8765
```

## Parallel Suites, Leaderboards & Proof Bundles

`--max-usd` applies to the entire suite or fixed-seed batch. Capped suites use one worker. Unknown prices or missing usage stop further budgeted calls. The local estimate can differ from the provider invoice. Use a provider-side limit when you need a billing ceiling.

The offline gate accepts repeated `--model` or a comma-separated `--models` list. With a limit it exits with code 2 if the estimate is over budget or pricing is unknown. Resume accepts matching v1.0.1 checkpoints, preserves known spend and retries unscored trials. See the [release notes](docs/releases/v1.0.1.md) for compatibility details.

```bash
# 1) Pre-flight dry-run cost estimate
openocto suite --suite openocto-core-v1 \
  --model openai:gpt-5.4 --model anthropic:claude-sonnet-4-6 --model gemini:gemini-2.5-pro \
  --workers 4 --max-usd 10.00 --dry-run

# 2) Run a checkpointed matrix with a shared estimated budget
OPENOCTO_ALLOW_PAID_API=true openocto suite --suite openocto-quick-v1 \
  --model engineering --model openai:gpt-5.4 --max-usd 2.00

# 3) Export static interactive leaderboard HTML + JSON + SVG verification badge
openocto leaderboard runs --export site/leaderboard

# 4) Seal & independently verify a tamper-evident cryptographic proof bundle
openocto certify runs/TRIAL_1 runs/TRIAL_2 --output release-proof.zip
openocto verify-bundle release-proof.zip
```

## Closed-Loop Data Flywheel

LeRobot exports pair each action with its pre-action joint and gripper state. The exporter reports skipped historical episodes when these samples are missing. SFT and DPO recover visual targets from supported engineering recordings and skip incomplete examples.

```bash
# Export verified successful trials as multimodal SFT JSONL
openocto export-dataset runs --format sft --output data/sft.jsonl

# Pair same-seed verified pass vs fail runs into DPO preference pairs
openocto export-dataset runs --format dpo --output data/dpo.jsonl

# Export low-level 200 Hz trajectories into LeRobot v2.1 Parquet format
openocto export-dataset runs --format lerobot --output data/lerobot_v21
```

## Import Any Realistic 3D Scene (`.glb`, `.gltf`, `.obj`, `.stl`, MJCF `.xml`, Declarative JSON)

Drop ANY 3D model from Blender / Sketchfab / CAD / YCB / Objaverse / 3DGS-mesh OR any existing MuJoCo `.xml` environment — OpenOcto automatically normalizes units, extracts textures, mounts the Franka Panda arm + calibrated RGB-D & perspective cameras, compiles real MuJoCo contact physics, and seals all mesh/texture SHA-256 digests into `physics_fingerprint`:

```bash
# Synthesize a complete PBR 3D physical benchmark scene from one Chinese or English sentence
openocto generate-scene "橡木厨房台面，把红色咖啡杯放到蓝色杯垫上，不要碰倒旁边的绿色玻璃瓶" --preview

# Import a .glb / .obj / .stl 3D model onto a textured tabletop and render previews
openocto import-scene my_coffee_mug.glb --surface oak_wood --size 0.065 --preview

# Auto-mount Franka Panda into ANY raw MuJoCo MJCF .xml 3D room
openocto import-scene my_kitchen_room.xml --preview

# Inspect decoupled robot arm embodiment profiles
openocto robots

# Launch the Arena with your custom 3D scene loaded (saved scenes also auto-reload across restarts)
openocto --scene path/to/scene_my_coffee_mug.scene.json serve --scenario scene_my_coffee_mug
```

Or open the **3D Scene Studio** tab at `http://127.0.0.1:8765` to generate scenes from text, drag-and-drop objects/zones on the 2D workspace map, upload 3D meshes/MJCF rooms, or author declarative `openocto-scene-v1` blueprints with independent predicates (`in_zone`, `on_top_of`, `upright`, `undisturbed`, `hazard_free`). A ready-to-use GitHub Actions regression workflow is also included at `.github/workflows/benchmark-gate.yml`.

## External Scenario Packages & Commercial Architecture

OpenOcto supports explicitly allowlisted external scenario packages via the `openocto.scenarios` entry-point group (see [external scenarios](docs/external-scenarios.md) and [starter package](examples/external_scenario/README.md))—ideal for private held-out enterprise evaluation packs. See [docs/COMMERCIAL_BLUEPRINT.md](docs/COMMERCIAL_BLUEPRINT.md) for the Open-Core monetization and certification architecture.

## Verification & Historical Evidence

```bash
# Full offline CPU + physics test suite
MUJOCO_GL=disable uv run --frozen pytest -m 'not live_api and not rendering'
# Full suite including offscreen GPU rendering
uv run --frozen pytest -m 'not live_api'
# Lint check
uv run --frozen ruff check .
```

Historical V0.1–V0.3 reports remain preserved unchanged under [docs/v0.3-execution-report.md](docs/v0.3-execution-report.md), [docs/v0.2-execution-report.md](docs/v0.2-execution-report.md), and [docs/execution-report.md](docs/execution-report.md).

## Built with

Built by **Rozooka Industries**, using [Inspect Robots](https://github.com/robocurve/inspect-robots), [MuJoCo](https://mujoco.org/), [Mink](https://github.com/kevinzakka/mink), [Rerun](https://rerun.io/), and the MuJoCo Menagerie Franka Panda assets. OpenOcto's original code is [MIT licensed](LICENSE).
