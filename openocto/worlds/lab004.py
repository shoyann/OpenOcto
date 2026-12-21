"""LAB-004: sequential 3-tier vertical tower stacking (Red -> Green -> Blue)."""
from __future__ import annotations

from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

from openocto.worlds.extended_panda import ExtendedPandaWorld, extended_tabletop_root
from openocto.worlds.panda import GraspProfile

BLOCK_HALF_SIZE = np.array([0.025, 0.018, 0.022])
BLOCK_MASS = 0.08
BLOCK_FRICTION = (1.4, 0.025, 0.002)
PAD_CENTER = (0.62, 0.0)
PAD_HALF_SIZE = 0.082
PAD_TOP = 0.012
SLOT_X = 0.375
SLOT_YS = (-0.19, 0.0, 0.19)
SLOT_JITTER_X = 0.014
SLOT_JITTER_Y = 0.012
STACK_XY_TOLERANCE = 0.024
SUPPORT_HEIGHT_TOLERANCE = 0.007
SUPPORT_CONTACT_DISTANCE = 0.003
UPRIGHT_COS_MIN = 0.94


def _scene_xml(width: int, height: int, timestep: float, *, perturbation=None) -> str:
    root = extended_tabletop_root(width, height, timestep, "OpenOcto LAB-004", perturbation=perturbation)
    body = root.find("worldbody")
    ET.SubElement(
        body,
        "geom",
        name="target_pad",
        type="box",
        pos=f"{PAD_CENTER[0]} {PAD_CENTER[1]} {PAD_TOP / 2}",
        size=f"{PAD_HALF_SIZE} {PAD_HALF_SIZE} {PAD_TOP / 2}",
        rgba=".05 .68 .78 1",
        friction="1.1 .02 .001",
    )
    specs = (
        ("red_block", -0.19, ".88 .04 .04 1"),
        ("green_block", 0.0, ".05 .68 .10 1"),
        ("blue_block", 0.19, ".05 .18 .88 1"),
    )
    for name, y, rgba in specs:
        block = ET.SubElement(body, "body", name=name, pos=f"{SLOT_X} {y} {BLOCK_HALF_SIZE[2]}")
        ET.SubElement(block, "freejoint", name=f"{name}_joint")
        ET.SubElement(
            block,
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


class TowerStackingWorld(ExtendedPandaWorld):
    """Three-block sequential vertical stacking with contact-chain verification."""

    object_body_names = ("red_block", "green_block", "blue_block")
    grasp_profile = GraspProfile(0.014, 0.028, 0.033)

    def scene_xml(self, width: int, height: int, timestep: float) -> str:
        return _scene_xml(width, height, timestep, perturbation=getattr(self, "perturbation", None))

    def _reset_objects(self, rng: np.random.Generator) -> None:
        order = rng.permutation(3)
        for idx, name in enumerate(self.object_body_names):
            y_base = SLOT_YS[int(order[idx])]
            x = SLOT_X + float(rng.uniform(-SLOT_JITTER_X, SLOT_JITTER_X))
            y = y_base + float(rng.uniform(-SLOT_JITTER_Y, SLOT_JITTER_Y))
            adr = self.model.joint(f"{name}_joint").qposadr[0]
            self.data.qpos[adr : adr + 7] = [x, y, float(BLOCK_HALF_SIZE[2]), 1, 0, 0, 0]

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self._initial_positions = self.data.xpos[self._object_ids].copy()
        self._had_grasp = [False, False, False]

    def step(self, action: Sequence[float]) -> dict:
        status = super().step(action)
        contacts = self.finger_contacts_by_body()
        aperture = float(np.sum(self.data.qpos[7:9]))
        closing = 0.012 < aperture < 0.065 and self._last_gripper < 0.3
        for idx, bid in enumerate(self._object_ids):
            self._had_grasp[idx] |= closing and len(contacts[bid]) == 2
        return status

    def _geom_contact(self, geom_a: int, geom_b: int) -> bool:
        pair = {geom_a, geom_b}
        return any(
            {int(c.geom1), int(c.geom2)} == pair and c.dist < SUPPORT_CONTACT_DISTANCE
            for c in self.data.contact[: self.data.ncon]
        )

    def evaluate(self) -> dict:
        contacts = self.finger_contacts_by_body()
        pad_geom = self.model.geom("target_pad").id
        geoms = [self.model.geom(f"{name}_body").id for name in self.object_body_names]
        positions = [self.data.xpos[bid] for bid in self._object_ids]
        rotations = [self.data.xmat[bid].reshape(3, 3) for bid in self._object_ids]
        upright = [float(rot[2, 2]) >= UPRIGHT_COS_MIN for rot in rotations]
        released = [not bool(contacts[bid]) for bid in self._object_ids]

        block_h = float(2.0 * BLOCK_HALF_SIZE[2])
        # Layer 1: Red on cyan pad
        red_ext = np.abs(rotations[0]) @ BLOCK_HALF_SIZE
        red_inside_pad = bool(
            np.all(np.abs(positions[0][:2] - np.asarray(PAD_CENTER)) + red_ext[:2] <= PAD_HALF_SIZE)
        )
        red_height_ok = abs(float(positions[0][2] - red_ext[2] - PAD_TOP)) < SUPPORT_HEIGHT_TOLERANCE
        red_contact_pad = self._geom_contact(geoms[0], pad_geom)
        layer1_ok = bool(red_inside_pad and red_height_ok and red_contact_pad and upright[0] and released[0] and self._had_grasp[0])

        # Layer 2: Green stacked on Red
        xy_gr = float(np.linalg.norm(positions[1][:2] - positions[0][:2]))
        dz_gr = float(positions[1][2] - positions[0][2])
        green_on_red = bool(
            xy_gr <= STACK_XY_TOLERANCE
            and abs(dz_gr - block_h) < SUPPORT_HEIGHT_TOLERANCE * 1.3
            and self._geom_contact(geoms[1], geoms[0])
            and upright[1]
            and released[1]
            and self._had_grasp[1]
        )

        # Layer 3: Blue stacked on Green
        xy_bg = float(np.linalg.norm(positions[2][:2] - positions[1][:2]))
        dz_bg = float(positions[2][2] - positions[1][2])
        blue_on_green = bool(
            xy_bg <= STACK_XY_TOLERANCE
            and abs(dz_bg - block_h) < SUPPORT_HEIGHT_TOLERANCE * 1.3
            and self._geom_contact(geoms[2], geoms[1])
            and upright[2]
            and released[2]
            and self._had_grasp[2]
        )

        metrics = self.stability_metrics()
        actions = bool(self.control_steps > 100 and self._arm_distance > 0.15 and all(self._had_grasp))
        constraints_ok = self._constraint_violation is None
        success = bool(layer1_ok and green_on_red and blue_on_green and metrics["stable"] and actions and constraints_ok)

        progress = 0.0
        if layer1_ok:
            progress += 0.33
            if green_on_red:
                progress += 0.33
                if blue_on_green:
                    progress += 0.34 if metrics["stable"] else 0.24
        return {
            "scoring_version": "lab004-tower-stack-v1",
            "success": success,
            "progress_score": round(progress, 4),
            **metrics,
            "real_actions": actions,
            "constraints_ok": constraints_ok,
            "constraint_violation": self._constraint_violation,
            "layers": {
                "red_base": {
                    "ok": layer1_ok,
                    "inside_pad": red_inside_pad,
                    "height_ok": red_height_ok,
                    "pad_contact": red_contact_pad,
                    "upright": upright[0],
                    "released": released[0],
                    "bilateral_grasp_observed": bool(self._had_grasp[0]),
                    "position": positions[0].tolist(),
                },
                "green_middle": {
                    "ok": green_on_red,
                    "xy_offset_m": round(xy_gr, 5),
                    "dz_m": round(dz_gr, 5),
                    "contact_red": self._geom_contact(geoms[1], geoms[0]),
                    "upright": upright[1],
                    "released": released[1],
                    "bilateral_grasp_observed": bool(self._had_grasp[1]),
                    "position": positions[1].tolist(),
                },
                "blue_top": {
                    "ok": blue_on_green,
                    "xy_offset_m": round(xy_bg, 5),
                    "dz_m": round(dz_bg, 5),
                    "contact_green": self._geom_contact(geoms[2], geoms[1]),
                    "upright": upright[2],
                    "released": released[2],
                    "bilateral_grasp_observed": bool(self._had_grasp[2]),
                    "position": positions[2].tolist(),
                },
            },
            "perturbation": self.perturbation,
            "control_steps": self.control_steps,
            "simulated_seconds": self.control_steps * self.dt,
        }


def task_configuration() -> dict:
    return {
        "block_half_size": BLOCK_HALF_SIZE.tolist(),
        "block_mass": BLOCK_MASS,
        "block_friction": list(BLOCK_FRICTION),
        "pad_center": list(PAD_CENTER),
        "pad_half_size": PAD_HALF_SIZE,
        "pad_top": PAD_TOP,
        "slot_x": SLOT_X,
        "slot_ys": list(SLOT_YS),
        "stack_xy_tolerance": STACK_XY_TOLERANCE,
        "support_height_tolerance": SUPPORT_HEIGHT_TOLERANCE,
        "support_contact_distance": SUPPORT_CONTACT_DISTANCE,
        "upright_cos_min": UPRIGHT_COS_MIN,
    }
