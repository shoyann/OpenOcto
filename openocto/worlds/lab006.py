"""LAB-006: non-prehensile push-to-goal with an oversized ungraspable puck."""
from __future__ import annotations

from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

from openocto.worlds.extended_panda import ExtendedPandaWorld, extended_tabletop_root
from openocto.worlds.panda import GraspProfile

# 104mm x 104mm x 40mm: physically wider than the 80mm Panda gripper opening!
PUCK_HALF_SIZE = np.array([0.052, 0.052, 0.020])
PUCK_MASS = 0.14
PUCK_FRICTION = (0.35, 0.005, 0.0005)
GOAL_HALF_SIZE = 0.088
GOAL_TOLERANCE_M = 0.062
MINIMUM_PUSH_DISPLACEMENT = 0.07
UPRIGHT_COS_MIN = 0.94


def _scene_xml(width: int, height: int, timestep: float, *, perturbation=None) -> str:
    root = extended_tabletop_root(width, height, timestep, "OpenOcto LAB-006", perturbation=perturbation)
    body = root.find("worldbody")
    # Flush visual goal zone (no step edge so puck slides cleanly into target)
    ET.SubElement(
        body,
        "geom",
        name="goal_mat",
        type="box",
        pos="0.61 0.0 0.0008",
        size=f"{GOAL_HALF_SIZE} {GOAL_HALF_SIZE} 0.0008",
        rgba=".05 .72 .82 1",
        contype="0",
        conaffinity="0",
    )
    puck = ET.SubElement(body, "body", name="orange_puck", pos="0.39 0.0 0.020")
    ET.SubElement(puck, "freejoint", name="orange_puck_joint")
    ET.SubElement(
        puck,
        "geom",
        name="orange_puck_body",
        type="box",
        size=" ".join(str(x) for x in PUCK_HALF_SIZE),
        rgba=".95 .45 .04 1",
        mass=str(PUCK_MASS),
        friction=" ".join(str(x) for x in PUCK_FRICTION),
        condim="4",
    )
    return ET.tostring(root, encoding="unicode")


class PushToGoalWorld(ExtendedPandaWorld):
    """Non-prehensile manipulation: push a 104 mm oversized puck onto a flush goal zone."""

    object_body_names = ("orange_puck",)
    grasp_profile = GraspProfile(0.014, 0.028, 0.032)
    push_height = 0.032
    push_approach_backoff = 0.088
    push_speed = 0.10

    def scene_xml(self, width: int, height: int, timestep: float) -> str:
        return _scene_xml(width, height, timestep, perturbation=getattr(self, "perturbation", None))

    def _reset_objects(self, rng: np.random.Generator) -> None:
        # Vary starting Y slightly and keep clear lane toward goal mat at (0.61, 0.0)
        x = 0.39 + float(rng.uniform(-0.02, 0.02))
        y = float(rng.uniform(-0.06, 0.06))
        adr = self.model.joint("orange_puck_joint").qposadr[0]
        self.data.qpos[adr : adr + 7] = [x, y, float(PUCK_HALF_SIZE[2]), 1, 0, 0, 0]

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self._goal_xy = np.array([0.61, 0.0])
        self._initial_position = self.data.xpos[self._object_ids[0]].copy()
        self._initial_distance = float(np.linalg.norm(self._initial_position[:2] - self._goal_xy))
        self._had_contact = False

    def step(self, action: Sequence[float]) -> dict:
        status = super().step(action)
        contacts = self.finger_contacts_by_body()
        if contacts[self._object_ids[0]]:
            self._had_contact = True
        return status

    def evaluate(self) -> dict:
        bid = self._object_ids[0]
        pos = self.data.xpos[bid]
        rot = self.data.xmat[bid].reshape(3, 3)
        upright = float(rot[2, 2]) >= UPRIGHT_COS_MIN
        dist_to_goal = float(np.linalg.norm(pos[:2] - self._goal_xy))
        displacement = float(np.linalg.norm(pos[:2] - self._initial_position[:2]))
        on_table = abs(float(pos[2] - PUCK_HALF_SIZE[2])) < 0.008
        inside_goal = dist_to_goal <= GOAL_TOLERANCE_M
        metrics = self.stability_metrics()
        actions = bool(self.control_steps > 100 and self._arm_distance > 0.10 and self._had_contact)
        constraints_ok = self._constraint_violation is None
        success = bool(
            inside_goal
            and on_table
            and upright
            and displacement >= MINIMUM_PUSH_DISPLACEMENT
            and metrics["stable"]
            and actions
            and constraints_ok
        )
        reduction = max(0.0, (self._initial_distance - dist_to_goal) / max(self._initial_distance, 1e-6))
        progress = 1.0 if success else min(0.90, round(reduction, 4))
        return {
            "scoring_version": "lab006-push-goal-v1",
            "success": success,
            "progress_score": round(progress, 4),
            **metrics,
            "real_actions": actions,
            "constraints_ok": constraints_ok,
            "constraint_violation": self._constraint_violation,
            "puck": {
                "position": pos.tolist(),
                "goal_xy": self._goal_xy.tolist(),
                "distance_to_goal_m": round(dist_to_goal, 5),
                "initial_distance_m": round(self._initial_distance, 5),
                "displacement_m": round(displacement, 5),
                "inside_goal": inside_goal,
                "on_table": on_table,
                "upright": upright,
                "finger_contact_observed": bool(self._had_contact),
            },
            "perturbation": self.perturbation,
            "control_steps": self.control_steps,
            "simulated_seconds": self.control_steps * self.dt,
        }


def task_configuration() -> dict:
    return {
        "puck_half_size": PUCK_HALF_SIZE.tolist(),
        "puck_mass": PUCK_MASS,
        "puck_friction": list(PUCK_FRICTION),
        "goal_half_size": GOAL_HALF_SIZE,
        "goal_tolerance_m": GOAL_TOLERANCE_M,
        "minimum_push_displacement": MINIMUM_PUSH_DISPLACEMENT,
    }
