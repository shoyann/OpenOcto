"""LAB-005: clutter unblocking & causal precondition planning."""
from openocto.worlds.perturbations import PERTURBATION_PROFILES
from .base import ScenarioSpec
from .panda import REQUIREMENTS, SAFETY, capabilities, embodiment, evaluate


def world(settings, *, render=True):
    from openocto.worlds.lab005 import ClutterUnblockingWorld
    return ClutterUnblockingWorld(
        seed=settings.seed,
        width=settings.render_width,
        height=settings.render_height,
        timestep=settings.physics_dt,
        render=render,
        perturbation_profile=getattr(settings, "perturbation_profile", "nominal"),
    )


def engineering(frame, plan, emit):
    from openocto.agents.extended_engineering import ClutterUnblockingEngineeringPolicy
    return ClutterUnblockingEngineeringPolicy(frame, plan, emit)


def physics_configuration(embodiment_obj):
    from openocto.physics_fingerprint import panda_configuration, semantic_implementation_digest
    from openocto.worlds.lab005 import task_configuration
    configuration = panda_configuration(embodiment_obj)
    w = embodiment_obj.world
    configuration["scorer"]["unblock_task_parameters"] = task_configuration()
    configuration["implementation"]["unblock_helpers_sha256"] = semantic_implementation_digest(
        w._on_pad, task_configuration,
    )
    return configuration


SCENARIO = ScenarioSpec(
    id="lab005",
    revision="lab005-v1.0",
    name="LAB-005 / Clutter Unblocking",
    description="Clear an obstructing yellow block off the blue pad onto purple staging before placing the red block, protecting a fragile cylinder.",
    instruction=(
        "The blue destination pad is blocked by a yellow block. First move the yellow blocker block onto the purple staging pad, "
        "then place the red block onto the cleared blue destination pad. Keep the tall green cylinder upright and undisturbed."
    ),
    benchmark_seeds=(5000, 5001, 5002, 5003),
    control_step_budget=22000,
    robot="MuJoCo Menagerie Franka Panda",
    backend="mujoco",
    scoring_version="lab005-unblock-v2",
    score_description="Yellow cleared to purple pad, red placed on blue pad, tall green cylinder upright and undisturbed, 0.5s stable",
    capabilities=capabilities(
        "Pick one visible block by selecting the centre of its flat top surface.",
        "Place the held block onto the centre of an unobstructed destination pad.",
    ),
    policy_guidance=(
        "Resolve the precondition first: remove the yellow blocker from the blue pad to the purple pad before moving the red block. "
        "Do not touch or disturb the tall green cylinder."
    ),
    safety_constraints=SAFETY,
    requirements=(*REQUIREMENTS, "Multi-camera RGB-D + perspective view"),
    perturbation_profiles=tuple(PERTURBATION_PROFILES),
    world_factory=world,
    embodiment_factory=embodiment,
    evaluator=evaluate,
    engineering_policy_factory=engineering,
    physics_configuration_factory=physics_configuration,
)
