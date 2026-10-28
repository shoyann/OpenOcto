"""LAB-003: initial relational sorting with a continuously protected reference."""
from __future__ import annotations

from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

from openocto.worlds.panda import GraspProfile, PandaWorld, tabletop_root

BLOCK_HALF_SIZE = np.array([0.025, 0.018, 0.025])
BLOCK_MASS = 0.08
BLOCK_FRICTION = (1.3, 0.02, 0.002)
PAD_CENTERS = {"blue": (0.62, -0.17), "yellow": (0.62, 0.17)}
PAD_HALF_SIZE = 0.075
PAD_TOP = 0.012
RED_X_RANGE = (0.345, 0.375)
RED_ROW_Y = 0.15
RED_Y_JITTER = 0.012
GREEN_X_RANGE = (0.465, 0.475)
GREEN_Y_RANGE = (0.07, 0.09)
INITIAL_DISTANCE_MARGIN = 0.05
PROTECTED_TRANSLATION_LIMIT = 0.005
PROTECTED_ROTATION_LIMIT = 0.05
SUPPORT_HEIGHT_TOLERANCE = 0.006
SUPPORT_CONTACT_DISTANCE = 0.002
MINIMUM_RED_DISPLACEMENT = 0.05


def _scene_xml(width: int, height: int, timestep: float) -> str:
    root = tabletop_root(width, height, timestep, "OpenOcto LAB-003")
    body = root.find("worldbody")
    for color, xy in PAD_CENTERS.items():
        ET.SubElement(
            body, "geom", name=f"{color}_pad", type="box",
            pos=f"{xy[0]} {xy[1]} {PAD_TOP / 2}",
            size=f"{PAD_HALF_SIZE} {PAD_HALF_SIZE} {PAD_TOP / 2}",
            rgba=".035 .15 .85 1" if color == "blue" else ".90 .75 .025 1",
            friction="1 .02 .001",
        )
    for name, y in (("red_a", -0.15), ("red_b", 0.15), ("green", 0.08)):
        block = ET.SubElement(body, "body", name=name, pos=f"{.47 if name == 'green' else .36} {y} .025")
        ET.SubElement(block, "freejoint", name=f"{name}_joint")
        ET.SubElement(
            block, "geom", name=f"{name}_body", type="box",
            size=" ".join(str(x) for x in BLOCK_HALF_SIZE),
            rgba=".025 .65 .08 1" if name == "green" else ".88 .025 .025 1",
            mass=str(BLOCK_MASS), friction=" ".join(str(x) for x in BLOCK_FRICTION), condim="4",
        )
    return ET.tostring(root, encoding="unicode")


class RelationalSortingWorld(PandaWorld):
    """Ordinary Panda contact dynamics with private task-history predicates."""

    object_body_names = ("red_a", "red_b", "green")
    grasp_profile = GraspProfile(0.015, 0.030, 0.037)
    scene_xml = staticmethod(_scene_xml)

    def _reset_objects(self, rng: np.random.Generator) -> None:
        rows = rng.permutation((-1, 1))
        positions = [
            (rng.uniform(*RED_X_RANGE), row * RED_ROW_Y + rng.uniform(-RED_Y_JITTER, RED_Y_JITTER))
            for row in rows
        ]
        positions.append((rng.uniform(*GREEN_X_RANGE),
                          (-1 if self.seed % 2 == 0 else 1) * rng.uniform(*GREEN_Y_RANGE)))
        for name, (x, y) in zip(self.object_body_names, positions):
            address = self.model.joint(f"{name}_joint").qposadr[0]
            self.data.qpos[address:address + 7] = [x, y, float(BLOCK_HALF_SIZE[2]), 1, 0, 0, 0]

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self._initial_positions = self.data.xpos[self._object_ids].copy()
        self._initial_green_quaternion = self.data.xquat[self._object_ids[2]].copy()
        distances = np.linalg.norm(self._initial_positions[:2, :2] - self._initial_positions[2, :2], axis=1)
        if abs(float(distances[0] - distances[1])) < INITIAL_DISTANCE_MARGIN:
            raise ValueError("LAB-003 initial relation is ambiguous")
        self._assigned_pads = ("blue", "yellow") if distances[0] < distances[1] else ("yellow", "blue")
        self._initial_distances = distances
        self._had_grasp = [False, False]
        self._green_was_grasped = False
        self._green_max_translation = 0.0
        self._green_max_rotation = 0.0

    def _finger_contacts(self) -> dict[int, set[int]]:
        """Private per-object contact evidence; public feedback remains anonymous."""
        contacts = {body: set() for body in self._object_ids}
        for contact in self.data.contact[:self.data.ncon]:
            b1, b2 = (int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
            if b1 in self._finger_bodies and b2 in contacts:
                contacts[b2].add(b1)
            if b2 in self._finger_bodies and b1 in contacts:
                contacts[b1].add(b2)
        return contacts

    def _record_task_evidence(self) -> None:
        contacts = self._finger_contacts()
        aperture = float(np.sum(self.data.qpos[7:9]))
        closing = 0.012 < aperture < 0.065 and self._last_gripper < 0.3
        for index, body in enumerate(self._object_ids[:2]):
            self._had_grasp[index] |= closing and len(contacts[body]) == 2
        green = self._object_ids[2]
        self._green_was_grasped |= closing and len(contacts[green]) == 2
        self._green_max_translation = max(
            self._green_max_translation,
            float(np.linalg.norm(self.data.xpos[green] - self._initial_positions[2])),
        )
        dot = abs(float(np.dot(self.data.xquat[green], self._initial_green_quaternion)))
        self._green_max_rotation = max(self._green_max_rotation, float(2 * np.arccos(np.clip(dot, 0, 1))))

    def step(self, action: Sequence[float]) -> dict:
        status = super().step(action)
        self._record_task_evidence()
        return status

    def _placement(self, index: int, contacts: dict[int, set[int]]) -> dict:
        body = self._object_ids[index]
        pad = self._assigned_pads[index]
        position = self.data.xpos[body]
        rotation = self.data.xmat[body].reshape(3, 3)
        half_extents = np.abs(rotation) @ BLOCK_HALF_SIZE
        inside = bool(np.all(np.abs(position[:2] - np.asarray(PAD_CENTERS[pad]))
                             + half_extents[:2] <= PAD_HALF_SIZE))
        supported = abs(float(position[2] - half_extents[2] - PAD_TOP)) < SUPPORT_HEIGHT_TOLERANCE
        pad_geom = self.model.geom(f"{pad}_pad").id
        block_geom = self.model.geom(f"{self.object_body_names[index]}_body").id
        contact = any(
            {int(c.geom1), int(c.geom2)} == {pad_geom, block_geom} and c.dist < SUPPORT_CONTACT_DISTANCE
            for c in self.data.contact[:self.data.ncon]
        )
        displacement = float(np.linalg.norm(position[:2] - self._initial_positions[index, :2]))
        return {
            "assigned_pad": pad, "position": position.tolist(),
            "inside_destination": inside, "supported_height": bool(supported),
            "support_contact": bool(contact), "released": not bool(contacts[body]),
            "bilateral_grasp_observed": bool(self._had_grasp[index]),
            "horizontal_displacement_m": displacement,
            "relocated": displacement > MINIMUM_RED_DISPLACEMENT,
        }

    def evaluate(self) -> dict:
        contacts = self._finger_contacts()
        objects = {name: self._placement(i, contacts) for i, name in enumerate(self.object_body_names[:2])}
        placements = all(
            all(item[key] for key in ("inside_destination", "supported_height", "support_contact",
                                     "released", "bilateral_grasp_observed", "relocated"))
            for item in objects.values()
        )
        protected = (
            self._green_max_translation <= PROTECTED_TRANSLATION_LIMIT
            and self._green_max_rotation <= PROTECTED_ROTATION_LIMIT
            and not self._green_was_grasped
        )
        metrics = self.stability_metrics()
        actions = bool(self.control_steps > 100 and self._arm_distance > 0.10 and all(self._had_grasp))
        constraints_ok = self._constraint_violation is None
        return {
            "scoring_version": "lab003-relational-stability-v1",
            "success": bool(placements and protected and metrics["stable"] and actions and constraints_ok),
            **metrics, "real_actions": actions, "constraints_ok": constraints_ok,
            "constraint_violation": self._constraint_violation, "objects": objects,
            "initial_red_to_green_distances_m": self._initial_distances.tolist(),
            "protected_reference": {
                "undisturbed": bool(protected), "maximum_translation_m": self._green_max_translation,
                "maximum_rotation_rad": self._green_max_rotation,
                "bilateral_grasp_observed": bool(self._green_was_grasped),
            },
            "control_steps": self.control_steps, "simulated_seconds": self.control_steps * self.dt,
        }


def task_configuration() -> dict:
    """Live helper constants, deliberately explicit in the physical fingerprint."""
    return {
        "block_half_size": BLOCK_HALF_SIZE.tolist(), "block_mass": BLOCK_MASS,
        "block_friction": list(BLOCK_FRICTION), "pad_centers": {k: list(v) for k, v in PAD_CENTERS.items()},
        "pad_half_size": PAD_HALF_SIZE, "pad_top": PAD_TOP,
        "red_x_range": list(RED_X_RANGE), "red_row_y": RED_ROW_Y, "red_y_jitter": RED_Y_JITTER,
        "green_x_range": list(GREEN_X_RANGE), "green_y_range": list(GREEN_Y_RANGE),
        "initial_distance_margin": INITIAL_DISTANCE_MARGIN,
        "protected_translation_limit": PROTECTED_TRANSLATION_LIMIT,
        "protected_rotation_limit": PROTECTED_ROTATION_LIMIT,
        "support_height_tolerance": SUPPORT_HEIGHT_TOLERANCE,
        "support_contact_distance": SUPPORT_CONTACT_DISTANCE,
        "minimum_red_displacement": MINIMUM_RED_DISPLACEMENT,
    }
