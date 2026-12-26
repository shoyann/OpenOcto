"""LAB-008: long-horizon 4-object dual-zone packing with protected divider."""
from openocto.worlds.perturbations import PERTURBATION_PROFILES
from .base import ScenarioSpec
from .panda import REQUIREMENTS, SAFETY, capabilities, embodiment, evaluate


def world(settings, *, render=True):
    from openocto.worlds.lab008 import MultiObjectPackingWorld
    return MultiObjectPackingWorld(
        seed=settings.seed,
        width=settings.render_width,
        height=settings.render_height,
        timestep=settings.physics_dt,
        render=render,
        perturbation_profile=getattr(settings, "perturbation_profile", "nominal"),
    )


def engineering(frame, plan, emit):
    from openocto.agents.extended_engineering import MultiObjectPackingEngineeringPolicy
    return MultiObjectPackingEngineeringPolicy(frame, plan, emit)


def physics_configuration(embodiment_obj):
    from openocto.physics_fingerprint import panda_configuration, semantic_implementation_digest
    from openocto.worlds.lab008 import task_configuration
    configuration = panda_configuration(embodiment_obj)
    w = embodiment_obj.world
    configuration["scorer"]["packing_task_parameters"] = task_configuration()
    configuration["implementation"]["packing_helpers_sha256"] = semantic_implementation_digest(
        w._check_block, task_configuration,
    )
    return configuration


SCENARIO = ScenarioSpec(
    id="lab008",
    revision="lab008-v1.0",
    name="LAB-008 / Long-Horizon 4-Object Packing",
    description="Pack 2 red and 2 blue blocks side-by-side into their color-matched zones without colliding or disturbing the green divider.",
    instruction=(
        "Pack both red blocks onto the red zone and both blue blocks onto the blue zone so all four blocks rest flat "
        "side-by-side on their matching zones without stacking or knocking one another out. Leave the green divider block undisturbed."
    ),
    benchmark_seeds=(8000, 8001, 8002, 8003),
    control_step_budget=36000,
    robot="MuJoCo Menagerie Franka Panda",
    backend="mujoco",
    scoring_version="lab008-packing-v1",
    score_description="All 4 blocks flat and supported on matching color zones, released, grasped, green undisturbed, 0.5s stable",
    capabilities=capabilities(
        "Pick one unplaced red or blue block by selecting the centre of its flat top surface.",
        "Place the held block onto an unoccupied flat area inside its matching color zone so two blocks fit side-by-side.",
    ),
    policy_guidance=(
        "Four blocks must be packed (two per zone). Place the first and second blocks of each color at distinct offset positions "
        "within the zone rather than dropping the second block on top of the first. Leave the green center block untouched."
    ),
    safety_constraints=SAFETY,
    requirements=(*REQUIREMENTS, "Long-horizon multi-object spatial packing"),
    perturbation_profiles=tuple(PERTURBATION_PROFILES),
    world_factory=world,
    embodiment_factory=embodiment,
    evaluator=evaluate,
    engineering_policy_factory=engineering,
    physics_configuration_factory=physics_configuration,
)
