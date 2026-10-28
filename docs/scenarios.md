# Scenario development

V0.3 supports three built-in MuJoCo scenarios and explicitly enabled external
packages through one Inspect Robots execution path. The
[external package guide](external-scenarios.md) includes a separately installable
physical starter, entry-point declarations and validation commands.

| ID | Task | Default evaluation seeds | Default budget | Scorer |
|---|---|---|---:|---|
| `lab001` | Red/blue vial sorting | 1000–1009 | 20,000 physical steps | `lab001-stability-v2` |
| `lab002` | Rectangular block relocation | 2000–2002 | 12,000 physical steps | `lab002-stability-v1` |
| `lab003` | Relational sorting with protected reference | 3000–3003 | 20,000 physical steps | `lab003-relational-stability-v1` |

All use a Franka Panda, a downward parallel gripper, a calibrated RGB-D camera
and a 5 ms MuJoCo timestep. LAB-002 uses an 80 g, 50 × 36 × 50 mm block, randomized
initial XY and a physical 160 mm square destination pad. Its initial yaw is fixed.
It is a second physical task, not large-scale randomization or a kitchen system.
LAB-003 adds two identical red blocks, a green reference that must stay still,
and blue/yellow destinations. Its [frozen design](lab003-design.md) specifies
seed generation, initial relational assignment, physical evidence and scoring.

## Select and run

```bash
uv run --frozen openocto scenarios
uv run --frozen openocto engineering --scenario lab001 --seed 1000
uv run --frozen openocto engineering --scenario lab002 --seed 2000
```

The dashboard has one scenario selector. The selected scenario supplies its
preview, task instruction, seed default and step budget. The existing mode,
pause/resume/cancel and replay controls remain. `OPENOCTO_SCENARIO` sets a default
for environment-based configuration. Explicit CLI values take precedence.

The external operator helper supports `start --scenario lab002 --seed 2000`.
Every public observation advertises the scenario's capabilities. An external
operator must still inspect the actual image and choose each visual target.
Engineering runs use a separately labeled deterministic image selector, and
provide no evidence of model autonomy.

## What a definition owns

[`ScenarioSpec`](../openocto/scenarios/base.py) is a frozen composition record,
not a new simulator or rollout framework. It contains:

- Stable ID/revision, name, description and task instruction.
- Robot/backend requirements, safety descriptions and supported public capabilities.
- Default seeds, physical-step budget and timestep.
- World and embodiment factories, an independent evaluator and scorer description/version.
- An optional factory for a deterministic engineering diagnostic.

Each [`Capability`](../openocto/agents/contracts.py) names the public tool and
underlying skill operation, describes its use, and declares whether it requires
a visual target, counts as manipulation, or requests termination. The current
generic visual tool protocol supports either a normalized image target plus an
explanation or an explanation alone. Other argument modalities will need an
explicit protocol extension; this milestone does not claim to support every
possible robot/tool interface.

## Add a third scenario

1. Add a scenario-owned module defining geometry, deterministic reset, shape-specific
   control parameters and an independent success/failure predicate. For another
   Panda tabletop task, reuse `PandaWorld`; different robots can supply another
   Inspect-compatible embodiment factory.
2. Export a `ScenarioSpec` with world/embodiment/evaluation hooks, public capabilities
   and an optional engineering diagnostic. See [LAB-002](../openocto/scenarios/lab002.py).
3. Register it with `register_scenario(spec)` before resolving settings. For a
   built-in scenario, add its explicit registration to `scenarios/__init__.py`.
   External callers can import/register their module before calling the Python API.
4. Add deterministic reset, physical success/failure, safety, budget, information
   boundary and artifact tests for the new task. Freeze its protocol and scorer
   version before comparing results.

No change to the experiment runner, benchmark loop or generic GPT/external policy
is needed for a conforming scenario. There is no automatic plugin loader,
database or distributed execution layer.

The embodiment factory receives `(settings, scenario=..., checkpoint=...,
on_capture=...)` and returns an Inspect `EmbodimentBase`. For the current visual
policy integration, it also exposes `current_frame() -> RGBDFrame`,
`plan(operation, position) -> action rows`, `steps` and `initialization_steps`.
Its standard `info` describes the real action/observation spaces and control rate.
Every runnable scenario also supplies `physics_configuration_factory(embodiment)`.
It snapshots the loaded world and controller, scorer parameters/implementation,
and relevant runtime dependencies into the `world`, `controller`, `scorer`,
`implementation` and `runtime` component dictionaries. The scenario contract adds
its identity and computes a versioned digest. Use actual resolved values, not a
manually maintained revision string. Do not include changing trial state such as
step count or object poses; include the implementation and parameters that define
their seeded initialization. See [physics fingerprints](physics-fingerprints.md).
It must check cancellation before executing a step and account for a step even
if a fault is detected after integration. The evaluator callback receives the
embodiment; it returns an independent `success` and `scoring_version`, plus
privileged diagnostic fields. That callback and result never enter model inputs.

`tests/test_scenarios.py` registers an explicitly nonphysical third fixture with
custom tools and a two-dimensional action space. It executes through the same
runner and policies and tests independent success/failure, budgets, errors,
cancellation and leakage. This proves the extension seam, not physical capability.

## Results and compatibility

Every new run records `scenario_id`, `scenario_revision`, `scoring_version` and
`benchmark_protocol`, alongside code/asset fingerprints and dependencies. The
protocol snapshot contains exact seeds, instruction, timestep and resolved budget.
Aggregators compare stored snapshots and reject incompatible pooling. They
recognize the old V0.1 format separately; old files are never upgraded in place
or pooled with scenario-aware V0.2 records.

LAB-001 retains its physical scene revision and scoring version because its
numerical behavior was preserved. Fresh V0.2 executions have new run IDs and
source fingerprints. The published V0.1 Astra results remain historical model
evidence; V0.2 engineering validations are labeled separately.

## Current limits and V0.3 prerequisites

The concrete controller is still a downward-grasp Panda controller in a clear
workstation. New shapes need justified grasp profiles and contact tests. Mobile
robots, articulated doors and clutter planning require additional implementations.
The dashboard runs one experiment at a time. Policies do not learn between runs.

Before automatic failure discovery, define versioned scenario perturbation
parameters and valid ranges, persist exact sampled parameters and seeds, provide
deterministic replay of a discovered failure, and distinguish task failures from
safety/infrastructure aborts. A search loop then needs explicit trial budgets,
a held-out evaluation protocol and a failure record suitable for minimization.
No failure search, domain randomization or training system is implemented here.
