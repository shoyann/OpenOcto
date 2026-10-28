"""Rectangular-block relocation, a separate physical task."""
from .base import ScenarioSpec
from .panda import REQUIREMENTS, SAFETY, capabilities, embodiment, evaluate, physics_configuration


def world(settings, *, render=True):
    from openocto.worlds.lab002 import RelocationWorld
    return RelocationWorld(seed=settings.seed, width=settings.render_width, height=settings.render_height,
                           timestep=settings.physics_dt, render=render)


def engineering(frame, plan, emit):
    from openocto.agents.engineering import EngineeringPolicy
    return EngineeringPolicy(frame, plan, emit,
                             steps=(("red", "pick", True), ("blue", "place", True)))


SCENARIO = ScenarioSpec(
    id="lab002", revision="lab002-v0.2", name="LAB-002 / Object Relocation",
    description="Move a rectangular block from its initial region onto a destination pad.",
    instruction="Move the red rectangular block onto the blue destination pad and leave it supported and stable.",
    benchmark_seeds=(2000, 2001, 2002), control_step_budget=12000,
    robot="MuJoCo Menagerie Franka Panda", backend="mujoco", scoring_version="lab002-stability-v1",
    score_description="Block fully inside destination, supported and released, stable for 0.5s, with recorded bilateral grasp and real relocation",
    capabilities=capabilities("Pick the visible rectangular block. Select the centre of its flat top surface.",
                              "Place the held block. Select a flat interior point near the centre of the destination pad."),
    policy_guidance="The gripper stays downward. Select the block's flat top for pick and the visible interior of the destination pad for place.",
    safety_constraints=SAFETY, requirements=REQUIREMENTS,
    world_factory=world, embodiment_factory=embodiment, evaluator=evaluate,
    engineering_policy_factory=engineering,
    physics_configuration_factory=physics_configuration,
)
