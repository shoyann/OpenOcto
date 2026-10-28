"""Entry point and factories using only the installed OpenOcto public package."""
from openocto.scenarios import ScenarioSpec
from openocto.scenarios.panda import REQUIREMENTS, SAFETY, capabilities, embodiment, evaluate, physics_configuration


def world(settings, *, render=True):
    from .world import RelocationWorld
    return RelocationWorld(seed=settings.seed, width=settings.render_width, height=settings.render_height,
                           timestep=settings.physics_dt, render=render)


def engineering(frame, plan, emit):
    from openocto.agents.engineering import EngineeringPolicy
    return EngineeringPolicy(frame, plan, emit,
                             steps=(("red", "pick", True), ("blue", "place", True)))


SCENARIO = ScenarioSpec(
    id="external-relocation", revision="external-relocation-v1",
    name="External example / Block Relocation",
    description="An independently installed package owns this physical world, parameters and scorer.",
    instruction="Move the red rectangular block onto the blue destination pad and leave it supported and stable.",
    benchmark_seeds=(4000, 4001, 4002), control_step_budget=12000,
    robot="MuJoCo Menagerie Franka Panda", backend="mujoco", scoring_version="external-relocation-stability-v1",
    score_description="Released block supported inside the pad after physical grasp, relocation and 0.5s stability",
    capabilities=capabilities("Pick the red rectangular block at the centre of its flat top.",
                              "Place the held block at the visible centre of the blue destination pad."),
    policy_guidance="Use the visible flat top for pick and the interior of the pad for place.",
    safety_constraints=SAFETY, requirements=REQUIREMENTS,
    world_factory=world, embodiment_factory=embodiment, evaluator=evaluate,
    engineering_policy_factory=engineering, physics_configuration_factory=physics_configuration,
    contract_version=1,
    implementation_dependencies=("openocto_example_relocation", "openocto_example_relocation.scenario",
                                 "openocto_example_relocation.world"),
    asset_dependencies=("openocto_example_relocation:scene.json",),
)
