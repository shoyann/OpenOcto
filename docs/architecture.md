# OpenOcto architecture

V0.3 retains the shared execution architecture and adds explicit installed-package
loading before scenario settings are resolved, read-only verified trial inspection
and comparison, and a scenario-owned LAB-003 world, evaluator and RGB-D reference.
See [external packages](external-scenarios.md), [workbench workflow](workbench.md)
and [LAB-003 design](lab003-design.md). External physical dependencies and assets
are sealed alongside the model/controller/scorer fingerprint; full distribution
provenance is recorded separately. There is no database or second evaluation
lifecycle.

Scenario definitions and the developer extension contract are documented in
[scenarios.md](scenarios.md). The [pre-change assessment](v0.2-architecture-assessment.md)
records the V0.1 coupling and the migration baseline.

## Execution ownership

`openocto.evaluation.runner.run_episode` composes the actual pinned Inspect Robots
`Task`, `Scene`, `PolicyBase`, `EmbodimentBase`, `ActionChunk`, `ClampApprover`,
scorer and `eval()` loop. It does not implement a replacement benchmark scheduler.
`Settings.scenario_id` selects an explicitly registered `ScenarioSpec`. The spec
provides construction hooks, the independent evaluator, public capabilities and
the benchmark protocol. The runner has no LAB-specific imports or branches.
`run_benchmark` uses the selected spec's seed set, fixed instruction and resolved
budget: LAB-001 keeps 1000–1009/20,000 steps; LAB-002 uses 2000–2002/12,000 steps;
LAB-003 uses 3000–3003/20,000 steps.
Mixed scenarios, revisions, modes, models, scorers or protocols cannot contribute
to one pooled success rate. Each record retains its resolved protocol snapshot;
aggregation never consults today's registry to reinterpret historical results.

For the two Panda scenarios, each row of a skill trajectory is an Inspect Robots
`Action` containing absolute Cartesian `[x,y,z,gripper_open]`. Orientation stays
downward. Generic policies validate the plan against the bound action-space shape,
not a hardcoded four-dimensional array. The framework's
default controller schedules each action, retains approval events and writes
actions/observations into its JSON and binary replay files. Each executed action
causes exactly one `mujoco.mj_step`. High-level actions cost their full trajectory
length. Simulation initialization is explicitly separated from episode steps.

## Information boundaries

The policy receives a camera frame and a whitelist of public fields: robot joint
positions, end-effector position, gripper aperture, step count and public skill
feedback. It never receives object IDs, colors, transforms, segmentation labels,
ground-truth destinations, reward or scorer success. Camera RGB-D and calibration
are trusted perception inputs. The model sees only RGB, while the perception
adapter consumes metric depth.

`VisualTarget` validates a normalized `[left,top,right,bottom]` box and `[u,v]`
selection inside it. Coordinates use pixel centres: `u*(width-1)`, `v*(height-1)`.
A 5×5 depth patch constrained by the selected box rejects missing measurements
and sharp discontinuities. Pinhole backprojection and the calibrated camera pose
produce a world-space surface point. Workspace validation and the conventional
controller apply reachability constraints. Vial dimensions are generic priors;
no object identity or exact pose is consulted by that path.

The scenario's evaluator hook is privileged and independent. LAB-001 checks the matching tray
for each physical vial, support height, upright orientation, a trailing 0.5-second
stability window, actual arm motion and safety constraints. Its data can appear
in evaluator artifacts after execution, never in prompts or tool feedback.
LAB-002 separately requires the entire block footprint inside the destination,
support height and actual pad contact, release, observed bilateral grasp,
real relocation and the same temporal stability window.
Automatic verified success ends the trial; GPT's `finish` only requests settling
and evaluation and does not assert a successful score.

## GPT adapter

Inspect Robots agent 0.28.0 exports `ResponsesClient`, `Provider`, image encoding
and message types. Its built-in `LLMAgentPolicy` exposes joint/Cartesian tools and
has no public custom-tool injection point for validated visual selections. A
small `VisualPolicy` therefore reuses the client while replacing the tool surface
with capabilities supplied by the selected scenario. The two current scenarios
advertise `pick`, `place`, `observe_scene`, `get_robot_status`, and `finish`, with
different object/placement guidance. Neither generic policy receives factories
or evaluator state. Public allowlisting and credential redaction live in a shared
policy-contract module rather than the OpenAI transport implementation.

A bounded transport extension uses only `https://api.openai.com/v1/responses`;
it applies documented strict tool schemas, one tool at a time and an output-token
limit. It records numeric usage that this plugin version otherwise discards.
The upstream source is not modified. Full interaction history is retained for
the episode. Visible notes are the model's explicit explanation strings and
tool calls. Hidden/encrypted reasoning is not displayed or written as a thought
transcript. Key values and authorization headers never enter configuration/logs.

## Physics and control

The shared concrete `PandaWorld` builds on the pinned Menagerie Panda asset.
`LabWorld` and `RelocationWorld` supply scene geometry, object reset, known-shape
grasp parameters and independent predicates. Mink operates a separate
kinematic configuration to obtain joint targets; MuJoCo actuators move the real
simulated arm. No simulator free-body pose is changed after reset, and no weld,
attachment or kinematic shortcut carries vials. Grasp feedback uses two fingers
contacting the same dynamic body plus gripper aperture; it reveals no identity.

Skills expand approach, descend, close/open, lift and retreat waypoints with
smooth Cartesian paths, joint limits and target-rate limits. Collision/contact
checks and a workspace envelope guard this limited clear workstation. This is
not a general clutter-aware motion planner; clutter, tilted containers and new
asset dimensions require new validation.

## Recovery, timing and termination

Failed grasps return fresh visual/physical feedback so GPT can select again or
change plan. There is no two-retry rule. The primary task limit is physics steps.
Separate call/no-progress guards stop pathological infrastructure loops without
reporting a benchmark task failure. Cancellation and pause are checked before
every control step and model request. An in-flight synchronous HTTP call may
take up to the configured API timeout to return; the dashboard stays responsive.

Records distinguish `success`, `task_failure`, `budget_exhausted`, `cancelled`,
`technical_abort`, `safety_abort`, `blocked`, and sandbox `exploratory_complete`. Wall time,
simulation time, model inference time, actual HTTP requests, model calls,
manipulation attempts and token usage are separate. Cost is null/unknown.
`wall_seconds` is measured through simulation/model completion and resource
shutdown, before final video encoding and report generation. Final export time
can keep the dashboard busy but does not change the stored episode duration or
physics budget. Historical timing records are not rewritten.

## UI, artifacts and extension points

FastAPI serves a loopback dashboard; simulation runs in a worker thread. It shows
actual rendered frames and counters, while MuJoCo's native viewer provides the
interactive 3D window. Start, pause, resume, cancel, reset, mode and instruction
controls call the real runtime. Mutating endpoints restrict local browser origins.

Each run saves configuration, versions, a hash-chained JSONL event log, actual
PNG frames with simulation timestamps, MP4, a result JSON, an escaped HTML report
and an integrity manifest. Native Inspect Robots logs store actions and frames
for its replay tooling. The default lock includes Rerun SDK 0.40.0 and the runner
adds the existing Inspect Robots Rerun sink to create `replay.rrd`. An actual
recording was validated with `rerun rrd verify`. The fixed-seed aggregate distinguishes blocked/unexecuted trials
from model failures and excludes engineering, external-assistant and exploratory
runs from official API scoring. External assistant experiments have a separate
aggregate that checks operator identity, physical configuration, asset hashes and
independent scorer version before pooling outcomes.

New scenarios register their construction/evaluation hooks and public skills.
They reuse Inspect Robots' existing embodiment and policy interfaces. A third,
explicitly nonphysical test fixture demonstrates custom capabilities and a 2D
action space through the unchanged runner. That fixture is not robotics evidence.
The current concrete physical backend still supports only the Panda tabletop
family; new robots and action representations require compatible adapters. RSI,
failure search, learned policies, fluid simulation and a general-language benchmark
generator are deferred. Isaac Sim is a documented future backend, not an empty
adapter advertised as a working feature.
