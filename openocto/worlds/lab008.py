"""LAB-008: long-horizon 4-object dual-zone non-overlapping packing with protected divider."""
from __future__ import annotations

from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

from openocto.worlds.extended_panda import ExtendedPandaWorld, extended_tabletop_root
from openocto.worlds.panda import GraspProfile

BLOCK_HALF_SIZE = np.array([0.024, 0.017, 0.024])
BLOCK_MASS = 0.08
BLOCK_FRICTION = (1.3, 0.02, 0.002)
ZONE_CENTERS = {"red": (0.63, -0.17), "blue": (0.63, 0.17)}
ZONE_HALF_XY = (0.095, 0.105)
ZONE_TOP = 0.012
SUPPORT_HEIGHT_TOLERANCE = 0.006
SUPPORT_CONTACT_DISTANCE = 0.003
DIVIDER_MOVE_LIMIT = 0.006
MIN_DISPLACEMENT = 0.05


def _scene_xml(width: int, height: int, timestep: float, *, perturbation=None) -> str:
    root = extended_tabletop_root(width, height, timestep, "OpenOcto LAB-008", perturbation=perturbation)
    body = root.find("worldbody")
    for color, xy in ZONE_CENTERS.items():
        ET.SubElement(
            body,
            "geom",
            name=f"{color}_zone",
            type="box",
            pos=f"{xy[0]} {xy[1]} {ZONE_TOP / 2}",
            size=f"{ZONE_HALF_XY[0]} {ZONE_HALF_XY[1]} {ZONE_TOP / 2}",
            rgba=".76 .10 .10 1" if color == "red" else ".06 .22 .82 1",
            friction="1.0 .02 .001",
        )
    specs = (
        ("red_0", "0.35 -0.20 0.024", ".92 .04 .04 1"),
        ("red_1", "0.35 0.07 0.024", ".92 .04 .04 1"),
        ("blue_0", "0.35 -0.07 0.024", ".05 .24 .94 1"),
        ("blue_1", "0.35 0.20 0.024", ".05 .24 .94 1"),
        ("green_divider", "0.49 0.0 0.024", ".04 .68 .10 1"),
    )
    for name, pos, rgba in specs:
        blk = ET.SubElement(body, "body", name=name, pos=pos)
        ET.SubElement(blk, "freejoint", name=f"{name}_joint")
        ET.SubElement(
            blk,
            "geom",
            name=f"{name}_body",
            type="box",
            size=" ".join(str(x) for x in BLOCK_HALF_SIZE),
            rgba=rgba,
            mass=str(BLOCK_MASS),
            friction=" ".join(str(x) for x in BLOCK_FRICTION),
            condim="4",
        )
    return ET.tostring(root, encoding="unicode")


class MultiObjectPackingWorld(ExtendedPandaWorld):
    """Pack 2 red + 2 blue blocks neatly side-by-side in color zones without disturbing green."""

    object_body_names = ("red_0", "red_1", "blue_0", "blue_1", "green_divider")
    grasp_profile = GraspProfile(0.014, 0.029, 0.036)

    def scene_xml(self, width: int, height: int, timestep: float) -> str:
        return _scene_xml(width, height, timestep, perturbation=getattr(self, "perturbation", None))

    def _reset_objects(self, rng: np.random.Generator) -> None:
        slots = [
            (0.355, -0.21),
            (0.355, -0.07),
            (0.355, 0.07),
            (0.355, 0.21),
        ]
        order = rng.permutation(4)
        for idx, name in enumerate(self.object_body_names[:4]):
            sx, sy = slots[int(order[idx])]
            x = sx + float(rng.uniform(-0.012, 0.012))
            y = sy + float(rng.uniform(-0.010, 0.010))
            adr = self.model.joint(f"{name}_joint").qposadr[0]
            self.data.qpos[adr : adr + 7] = [x, y, float(BLOCK_HALF_SIZE[2]), 1, 0, 0, 0]
        gx = 0.485 + float(rng.uniform(-0.008, 0.008))
        gy = float(rng.uniform(-0.012, 0.012))
        adr_g = self.model.joint("green_divider_joint").qposadr[0]
        self.data.qpos[adr_g : adr_g + 7] = [gx, gy, float(BLOCK_HALF_SIZE[2]), 1, 0, 0, 0]

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self._initial_positions = self.data.xpos[self._object_ids].copy()
        self._had_grasp = [False, False, False, False]
        self._divider_grasped = False
        self._divider_max_disp = 0.0

    def step(self, action: Sequence[float]) -> dict:
        status = super().step(action)
        contacts = self.finger_contacts_by_body()
        aperture = float(np.sum(self.data.qpos[7:9]))
        closing = 0.012 < aperture < 0.065 and self._last_gripper < 0.3
        for idx in range(4):
            self._had_grasp[idx] |= closing and len(contacts[self._object_ids[idx]]) == 2
        div_bid = self._object_ids[4]
        self._divider_grasped |= closing and len(contacts[div_bid]) == 2
        self._divider_max_disp = max(
            self._divider_max_disp,
            float(np.linalg.norm(self.data.xpos[div_bid] - self._initial_positions[4])),
        )
        return status

    def _check_block(self, idx: int, color: str, contacts: dict[int, set[int]]) -> dict:
        bid = self._object_ids[idx]
        pos = self.data.xpos[bid]
        rot = self.data.xmat[bid].reshape(3, 3)
        ext = np.abs(rot) @ BLOCK_HALF_SIZE
        center = np.asarray(ZONE_CENTERS[color])
        inside = bool(
            abs(pos[0] - center[0]) + ext[0] <= ZONE_HALF_XY[0]
            and abs(pos[1] - center[1]) + ext[1] <= ZONE_HALF_XY[1]
        )
        height_ok = abs(float(pos[2] - ext[2] - ZONE_TOP)) < SUPPORT_HEIGHT_TOLERANCE
        zone_geom = self.model.geom(f"{color}_zone").id
        obj_geom = self.model.geom(f"{self.object_body_names[idx]}_body").id
        support_contact = any(
            {int(c.geom1), int(c.geom2)} == {zone_geom, obj_geom} and c.dist < SUPPORT_CONTACT_DISTANCE
            for c in self.data.contact[: self.data.ncon]
        )
        disp = float(np.linalg.norm(pos[:2] - self._initial_positions[idx, :2]))
        released = not bool(contacts[bid])
        ok = bool(inside and height_ok and support_contact and released and self._had_grasp[idx] and disp > MIN_DISPLACEMENT)
        return {
            "assigned_zone": color,
            "ok": ok,
            "inside_destination": inside,
            "supported_height": bool(height_ok),
            "support_contact": bool(support_contact),
            "released": released,
            "bilateral_grasp_observed": bool(self._had_grasp[idx]),
            "horizontal_displacement_m": round(disp, 5),
            "position": pos.tolist(),
        }

    def evaluate(self) -> dict:
        contacts = self.finger_contacts_by_body()
        items = {
            "red_0": self._check_block(0, "red", contacts),
            "red_1": self._check_block(1, "red", contacts),
            "blue_0": self._check_block(2, "blue", contacts),
            "blue_1": self._check_block(3, "blue", contacts),
        }
        packed_count = sum(1 for item in items.values() if item["ok"])
        divider_ok = bool(self._divider_max_disp <= DIVIDER_MOVE_LIMIT and not self._divider_grasped)
        metrics = self.stability_metrics()
        actions = bool(self.control_steps > 100 and self._arm_distance > 0.20 and all(self._had_grasp))
        constraints_ok = self._constraint_violation is None
        success = bool(packed_count == 4 and divider_ok and metrics["stable"] and actions and constraints_ok)
        progress = packed_count * 0.225 + (0.10 if divider_ok else 0.0)
        return {
            "scoring_version": "lab008-packing-v1",
            "success": success,
            "progress_score": round(progress, 4),
            "packed_count": packed_count,
            **metrics,
            "real_actions": actions,
            "constraints_ok": constraints_ok,
            "constraint_violation": self._constraint_violation,
            "objects": items,
            "protected_divider": {
                "undisturbed": divider_ok,
                "maximum_translation_m": round(self._divider_max_disp, 5),
                "bilateral_grasp_observed": bool(self._divider_grasped),
            },
            "perturbation": self.perturbation,
            "control_steps": self.control_steps,
            "simulated_seconds": self.control_steps * self.dt,
        }


def task_configuration() -> dict:
    return {
        "block_half_size": BLOCK_HALF_SIZE.tolist(),
        "zone_centers": {k: list(v) for k, v in ZONE_CENTERS.items()},
        "zone_half_xy": list(ZONE_HALF_XY),
        "zone_top": ZONE_TOP,
        "divider_move_limit": DIVIDER_MOVE_LIMIT,
    }
