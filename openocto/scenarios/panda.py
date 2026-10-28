"""Factory helpers for the two supported Panda tabletop scenarios."""
from openocto.agents.contracts import Capability


def capabilities(pick_description, place_description):
    return (
        Capability("pick", "pick", pick_description, requires_target=True, manipulation=True),
        Capability("place", "place", place_description, requires_target=True, manipulation=True),
        Capability("observe_scene", "observe", "Get an updated RGB camera observation."),
        Capability("get_robot_status", "status", "Get current robot feedback and a fresh observation."),
        Capability("finish", "finish", "Request a physical settling interval and independent evaluation; this does not declare success.", terminal=True),
    )


def embodiment(settings, *, scenario, checkpoint, on_capture):
    from openocto.embodiments import MujocoEmbodiment
    return MujocoEmbodiment(settings, scenario=scenario, checkpoint=checkpoint, on_capture=on_capture)


def evaluate(embodiment):
    return embodiment.world.evaluate()


def physics_configuration(embodiment):
    from openocto.physics_fingerprint import panda_configuration
    return panda_configuration(embodiment)


SAFETY = ("Cartesian workspace bounds", "Joint limits and target-rate limits",
          "Workspace object containment", "Unsafe arm penetration limit", "Finite state")
REQUIREMENTS = ("Franka Panda parallel gripper", "4D world XYZ and gripper command",
                "Downward-facing grasp", "Calibrated RGB-D camera", "MuJoCo contact physics")
