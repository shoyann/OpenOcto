"""LAB-004: sequential 3-tier vertical tower stacking scenario."""
from openocto.worlds.perturbations import PERTURBATION_PROFILES
from .base import ScenarioSpec
from .panda import REQUIREMENTS, SAFETY, capabilities, embodiment, evaluate


def world(settings, *, render=True):
    from openocto.worlds.lab004 import TowerStackingWorld
    return TowerStackingWorld(
        seed=settings.seed,
        width=settings.render_width,
        height=settings.render_height,
        timestep=settings.physics_dt,
        render=render,
        perturbation_profile=getattr(settings, "perturbation_profile", "nominal"),
    )


def engineering(frame, plan, emit):
    from openocto.agents.extended_engineering import TowerStackingEngineeringPolicy
    return TowerStackingEngineeringPolicy(frame, plan, emit)


def physics_configuration(embodiment_obj):
    from openocto.physics_fingerprint import panda_configuration, semantic_implementation_digest
    from openocto.worlds.lab004 import task_configuration
    configuration = panda_configuration(embodiment_obj)
    w = embodiment_obj.world
    configuration["scorer"]["tower_task_parameters"] = task_configuration()
    configuration["implementation"]["tower_helpers_sha256"] = semantic_implementation_digest(
        w._geom_contact, task_configuration,
    )
    return configuration


SCENARIO = ScenarioSpec(
    id="lab004",
    revision="lab004-v1.0",
    name="LAB-004 / 3-Tier Tower Stacking",
    description="Assemble an ordered 3-block vertical tower (Red bottom -> Green middle -> Blue top) on the cyan pad.",
    instruction=(
        "Build a 3-block vertical tower on the cyan pad: place the red block on the bottom, "
        "stack the green block directly on top of the red block, and stack the blue block directly on top of the green block. "
        "Leave the tower upright and stable."
    ),
    benchmark_seeds=(4000, 4001, 4002, 4003),
    control_step_budget=26000,
    robot="MuJoCo Menagerie Franka Panda",
    backend="mujoco",
    scoring_version="lab004-tower-stack-v1",
    score_description="Ordered 3-tier Red->Green->Blue contact chain on cyan pad, upright, released, grasped, and 0.5s stable",
    capabilities=capabilities(
        "Pick one visible block by selecting the centre of its flat top surface.",
        "Place the held block onto the cyan pad or precisely onto the flat top centre of the underlying tower block.",
    ),
    policy_guidance=(
        "Build bottom-up: red first on the cyan pad, then green centered on top of red, then blue centered on top of green. "
        "Select the exact centre of the supporting block's top face so the tower remains balanced."
    ),
    safety_constraints=SAFETY,
    requirements=(*REQUIREMENTS, "Multi-camera RGB-D + perspective view", "Adaptive vertical lift clearance"),
    perturbation_profiles=tuple(PERTURBATION_PROFILES),
    world_factory=world,
    embodiment_factory=embodiment,
    evaluator=evaluate,
    engineering_policy_factory=engineering,
    physics_configuration_factory=physics_configuration,
)
