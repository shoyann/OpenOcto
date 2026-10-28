"""The preserved V0.1 sample-sorting task and engineering protocol."""
from .base import ScenarioSpec
from .panda import REQUIREMENTS, SAFETY, capabilities, embodiment, evaluate, physics_configuration

INSTRUCTION = "Identify the red and blue sample vials and place each into the tray matching its color."
SEEDS = tuple(range(1000, 1010))


def world(settings, *, render=True):
    from openocto.worlds.lab001 import LabWorld
    return LabWorld(seed=settings.seed, width=settings.render_width, height=settings.render_height,
                    timestep=settings.physics_dt, render=render)


def engineering(frame, plan, emit):
    from openocto.agents.engineering import EngineeringPolicy
    return EngineeringPolicy(frame, plan, emit, steps=(
        ("red", "pick", False), ("red", "place", True),
        ("blue", "pick", False), ("blue", "place", True)))


SCENARIO = ScenarioSpec(
    id="lab001", revision="lab001-v0.1", name="LAB-001 / Sample Sorting",
    description="Sort two opaque colored vials into their matching physical trays.",
    instruction=INSTRUCTION, benchmark_seeds=SEEDS, control_step_budget=20000,
    robot="MuJoCo Menagerie Franka Panda", backend="mujoco", scoring_version="lab001-stability-v2",
    score_description="Two matching trays, upright supported vials, 0.5s physical stability and real robot actions required",
    capabilities=capabilities("Pick a visible vial. Select the centre of its top cap.",
                              "Place the held vial. Select a flat interior point near the centre of the receiving tray."),
    policy_guidance="The gripper stays downward. For pick select a visible vial cap; for place select the flat interior of your chosen tray.",
    safety_constraints=SAFETY, requirements=REQUIREMENTS,
    world_factory=world, embodiment_factory=embodiment, evaluator=evaluate,
    engineering_policy_factory=engineering,
    physics_configuration_factory=physics_configuration,
)
