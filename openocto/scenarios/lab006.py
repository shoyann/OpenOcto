"""LAB-006: non-prehensile push-to-goal with physical affordance reasoning."""
from openocto.agents.contracts import Capability
from openocto.worlds.perturbations import PERTURBATION_PROFILES
from .base import ScenarioSpec
from .panda import REQUIREMENTS, SAFETY, embodiment, evaluate


def world(settings, *, render=True):
    from openocto.worlds.lab006 import PushToGoalWorld
    return PushToGoalWorld(
        seed=settings.seed,
        width=settings.render_width,
        height=settings.render_height,
        timestep=settings.physics_dt,
        render=render,
        perturbation_profile=getattr(settings, "perturbation_profile", "nominal"),
    )


def engineering(frame, plan, emit):
    from openocto.agents.extended_engineering import PushToGoalEngineeringPolicy
    return PushToGoalEngineeringPolicy(frame, plan, emit)


def physics_configuration(embodiment_obj):
    from openocto.physics_fingerprint import panda_configuration, semantic_implementation_digest
    from openocto.worlds.lab006 import task_configuration
    configuration = panda_configuration(embodiment_obj)
    w = embodiment_obj.world
    configuration["scorer"]["push_task_parameters"] = task_configuration()
    configuration["implementation"]["push_helpers_sha256"] = semantic_implementation_digest(
        w.plan_skill, task_configuration,
    )
    return configuration


PUSH_CAPABILITIES = (
    Capability("pick", "pick", "Attempt a top-down parallel-jaw grasp (max gripper width 80 mm).", requires_target=True, manipulation=True),
    Capability("place", "place", "Place a currently held object onto a visible target surface.", requires_target=True, manipulation=True),
    Capability("push", "push", "Non-prehensile linear slide: push an object from start_target toward end_target using closed fingers.", requires_target=True, manipulation=True),
    Capability("observe_scene", "observe", "Get an updated RGB camera observation."),
    Capability("get_robot_status", "status", "Get current robot feedback and a fresh observation."),
    Capability("finish", "finish", "Request physical settling and independent evaluation; does not assert success.", terminal=True),
)


SCENARIO = ScenarioSpec(
    id="lab006",
    revision="lab006-v1.0",
    name="LAB-006 / Non-Prehensile Push",
    description="Slide an oversized 104 mm orange puck (too wide for the 80 mm gripper) onto the flush cyan target zone.",
    instruction=(
        "Move the wide orange puck onto the cyan goal zone so it rests stably inside the target area. "
        "Choose a physically appropriate manipulation skill for its size."
    ),
    benchmark_seeds=(6000, 6001, 6002, 6003),
    control_step_budget=16000,
    robot="MuJoCo Menagerie Franka Panda",
    backend="mujoco",
    scoring_version="lab006-push-goal-v1",
    score_description="Oversized puck slid onto cyan goal zone with verified finger contact, upright and 0.5s stable",
    capabilities=PUSH_CAPABILITIES,
    policy_guidance=(
        "The parallel gripper opens to at most 80 mm. Objects wider than the gripper cannot be grasped and must be pushed "
        "using the push skill (select start_target on the puck center and end_target on the cyan goal center)."
    ),
    safety_constraints=SAFETY,
    requirements=(*REQUIREMENTS, "Non-prehensile push skill"),
    perturbation_profiles=tuple(PERTURBATION_PROFILES),
    world_factory=world,
    embodiment_factory=embodiment,
    evaluator=evaluate,
    engineering_policy_factory=engineering,
    physics_configuration_factory=physics_configuration,
)
