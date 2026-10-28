"""Relational sorting of identical objects while protecting a third object."""
from .base import ScenarioSpec
from .panda import REQUIREMENTS, SAFETY, capabilities, embodiment, evaluate


def world(settings, *, render=True):
    from openocto.worlds.lab003 import RelationalSortingWorld
    return RelationalSortingWorld(
        seed=settings.seed, width=settings.render_width, height=settings.render_height,
        timestep=settings.physics_dt, render=render,
    )


def engineering(frame, plan, emit):
    from openocto.agents.lab003_engineering import RelationalEngineeringPolicy
    return RelationalEngineeringPolicy(frame, plan, emit)


def physics_configuration(embodiment):
    from openocto.physics_fingerprint import panda_configuration, semantic_implementation_digest
    from openocto.worlds.lab003 import task_configuration
    configuration = panda_configuration(embodiment)
    world = embodiment.world
    configuration["scorer"]["relational_task_parameters"] = task_configuration()
    configuration["implementation"]["relational_helpers_sha256"] = semantic_implementation_digest(
        world._finger_contacts, world._record_task_evidence, world._placement, task_configuration,
    )
    return configuration


SCENARIO = ScenarioSpec(
    id="lab003", revision="lab003-v0.3", name="LAB-003 / Relational Sorting",
    description="Sort two identical red blocks by their initial relation to a protected green reference.",
    instruction=("Place the red block that starts closest to the green reference block onto the blue pad. "
                 "Place the other red block onto the yellow pad. Leave the green block undisturbed throughout."),
    benchmark_seeds=(3000, 3001, 3002, 3003), control_step_budget=20000,
    robot="MuJoCo Menagerie Franka Panda", backend="mujoco",
    scoring_version="lab003-relational-stability-v1",
    score_description=("Both initially assigned reds fully supported on their pads, released and stable, "
                       "with individual bilateral grasps; green undisturbed throughout"),
    capabilities=capabilities(
        "Pick one visible block. Select the centre of its flat top surface.",
        "Place the held block. Select a flat interior point near the centre of the intended destination pad.",
    ),
    policy_guidance=("The gripper stays downward. Determine the red blocks' initial relation to green before "
                     "moving either red, and remember which remaining red belongs on the other pad. "
                     "Use visible flat top surfaces for picks and pad interiors for placements."),
    safety_constraints=SAFETY, requirements=REQUIREMENTS,
    world_factory=world, embodiment_factory=embodiment, evaluator=evaluate,
    engineering_policy_factory=engineering, physics_configuration_factory=physics_configuration,
)
