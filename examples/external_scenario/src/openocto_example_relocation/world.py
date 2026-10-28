"""A real contact-driven task with a scorer owned by this external package."""
from __future__ import annotations

from importlib.resources import files
import json
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

from openocto.worlds.panda import GraspProfile, PandaWorld, tabletop_root

PARAMETERS = json.loads(files(__package__).joinpath("scene.json").read_text())
BLOCK_HALF_SIZE = np.asarray(PARAMETERS["block_half_size"])
DESTINATION = PARAMETERS["destination"]
DESTINATION_HALF_SIZE = PARAMETERS["destination_half_size"]
DESTINATION_TOP = PARAMETERS["destination_top"]


def _scene_xml(width: int, height: int, timestep: float) -> str:
    root = tabletop_root(width, height, timestep, "OpenOcto External Relocation")
    body = root.find("worldbody")
    ET.SubElement(
        body, "geom", name="destination_base", type="box",
        pos=f"{DESTINATION[0]} {DESTINATION[1]} {DESTINATION_TOP / 2}",
        size=f"{DESTINATION_HALF_SIZE} {DESTINATION_HALF_SIZE} {DESTINATION_TOP / 2}",
        rgba=".035 .15 .85 1", friction="1 .02 .001",
    )
    block = ET.SubElement(body, "body", name="block", pos=".38 -.12 .025")
    ET.SubElement(block, "freejoint", name="block_joint")
    ET.SubElement(
        block, "geom", name="block_body", type="box", size=" ".join(map(str, BLOCK_HALF_SIZE)),
        rgba=".88 .025 .025 1", mass=".08", friction=" ".join(map(str, PARAMETERS["friction"])), condim="4",
    )
    return ET.tostring(root, encoding="unicode")


class RelocationWorld(PandaWorld):
    object_body_names = ("block",)
    grasp_profile = GraspProfile(0.015, 0.030, 0.037)
    scene_xml = staticmethod(_scene_xml)

    def _reset_objects(self, rng: np.random.Generator) -> None:
        address = self.model.joint("block_joint").qposadr[0]
        self.data.qpos[address:address + 7] = [
            0.38 + rng.uniform(-0.025, 0.025), -0.12 + rng.uniform(-0.035, 0.035),
            float(BLOCK_HALF_SIZE[2]), 1, 0, 0, 0,
        ]

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self._initial_position = self.data.xpos[self._object_ids[0]].copy()
        self._had_grasp = False
        self._maximum_lift = 0.0

    def step(self, action: Sequence[float]) -> dict:
        status = super().step(action)
        self._had_grasp |= bool(self.skill_result("status")["grasp_detected"])
        self._maximum_lift = max(self._maximum_lift,
                                 float(self.data.xpos[self._object_ids[0], 2] - self._initial_position[2]))
        return status

    def evaluate(self) -> dict:
        body = self._object_ids[0]
        position = self.data.xpos[body]
        half_extents = np.abs(self.data.xmat[body].reshape(3, 3)) @ BLOCK_HALF_SIZE
        inside = bool(np.all(np.abs(position[:2] - np.asarray(DESTINATION)) + half_extents[:2]
                             <= DESTINATION_HALF_SIZE))
        supported_height = abs(float(position[2] - half_extents[2] - DESTINATION_TOP)) < 0.006
        pad_geom = self.model.geom("destination_base").id
        block_geom = self.model.geom("block_body").id
        support_contact = any({int(c.geom1), int(c.geom2)} == {pad_geom, block_geom} and c.dist < 0.002
                              for c in self.data.contact[:self.data.ncon])
        released = not self.skill_result("status")["grasp_detected"]
        metrics = self.stability_metrics()
        displacement = float(np.linalg.norm(position[:2] - self._initial_position[:2]))
        actions = bool(self.control_steps > 100 and self._arm_distance > 0.10 and self._had_grasp)
        constraints_ok = self._constraint_violation is None
        success = bool(inside and supported_height and support_contact and released and metrics["stable"]
                       and actions and displacement > 0.05 and constraints_ok)
        return {
            "scoring_version": "external-relocation-stability-v1", "success": success, **metrics,
            "real_actions": actions, "constraints_ok": constraints_ok,
            "constraint_violation": self._constraint_violation,
            "object": {"position": position.tolist(), "inside_destination": inside,
                       "supported_height": bool(supported_height), "support_contact": bool(support_contact),
                       "released": bool(released), "bilateral_grasp_observed": bool(self._had_grasp),
                       "horizontal_displacement_m": displacement, "maximum_lift_m": self._maximum_lift},
            "control_steps": self.control_steps, "simulated_seconds": self.control_steps * self.dt,
        }
