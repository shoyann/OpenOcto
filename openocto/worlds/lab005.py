"""LAB-005: clutter unblocking & precondition planning with a fragile tall cylinder."""
from __future__ import annotations

from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

from openocto.worlds.extended_panda import ExtendedPandaWorld, extended_tabletop_root
from openocto.worlds.panda import GraspProfile

BLOCK_HALF_SIZE = np.array([0.025, 0.018, 0.025])
BLOCK_MASS = 0.08
BLOCK_FRICTION = (1.3, 0.02, 0.002)
FRAGILE_RADIUS = 0.017
FRAGILE_HALF_HEIGHT = 0.042
BLUE_PAD_CENTER = (0.62, 0.13)
PURPLE_PAD_CENTER = (0.62, -0.15)
PAD_HALF_SIZE = 0.075
PAD_TOP = 0.012
SUPPORT_HEIGHT_TOLERANCE = 0.006
SUPPORT_CONTACT_DISTANCE = 0.003
FRAGILE_TRANSLATION_LIMIT = 0.008
FRAGILE_UPRIGHT_COS_MIN = 0.95
MIN_DISPLACEMENT = 0.06
TARGET_MOTION_TOLERANCE = 0.008


def _scene_xml(width: int, height: int, timestep: float, *, perturbation=None) -> str:
    root = extended_tabletop_root(width, height, timestep, "OpenOcto LAB-005", perturbation=perturbation)
    body = root.find("worldbody")
    ET.SubElement(
        body,
        "geom",
        name="blue_pad",
        type="box",
        pos=f"{BLUE_PAD_CENTER[0]} {BLUE_PAD_CENTER[1]} {PAD_TOP / 2}",
        size=f"{PAD_HALF_SIZE} {PAD_HALF_SIZE} {PAD_TOP / 2}",
        rgba=".04 .16 .86 1",
        friction="1.0 .02 .001",
    )
    ET.SubElement(
        body,
        "geom",
        name="purple_pad",
        type="box",
        pos=f"{PURPLE_PAD_CENTER[0]} {PURPLE_PAD_CENTER[1]} {PAD_TOP / 2}",
        size=f"{PAD_HALF_SIZE} {PAD_HALF_SIZE} {PAD_TOP / 2}",
        rgba=".56 .16 .82 1",
        friction="1.0 .02 .001",
    )
    # Target red block
    red = ET.SubElement(body, "body", name="red_target", pos="0.37 -0.14 0.025")
    ET.SubElement(red, "freejoint", name="red_target_joint")
    ET.SubElement(
        red,
        "geom",
        name="red_target_body",
        type="box",
        size=" ".join(str(x) for x in BLOCK_HALF_SIZE),
        rgba=".88 .03 .03 1",
        mass=str(BLOCK_MASS),
        friction=" ".join(str(x) for x in BLOCK_FRICTION),
        condim="4",
    )
    # Yellow blocker sitting on top of the blue pad initially
    yellow = ET.SubElement(body, "body", name="yellow_blocker", pos=f"{BLUE_PAD_CENTER[0]} {BLUE_PAD_CENTER[1]} {PAD_TOP + BLOCK_HALF_SIZE[2]}")
    ET.SubElement(yellow, "freejoint", name="yellow_blocker_joint")
    ET.SubElement(
        yellow,
        "geom",
        name="yellow_blocker_body",
        type="box",
        size=" ".join(str(x) for x in BLOCK_HALF_SIZE),
        rgba=".92 .76 .03 1",
        mass=str(BLOCK_MASS),
        friction=" ".join(str(x) for x in BLOCK_FRICTION),
        condim="4",
    )
    # Tall fragile green cylinder that must stay upright and undisturbed
    fragile = ET.SubElement(body, "body", name="green_fragile", pos="0.49 0.02 0.042")
    ET.SubElement(fragile, "freejoint", name="green_fragile_joint")
    ET.SubElement(
        fragile,
        "geom",
        name="green_fragile_body",
        type="cylinder",
        size=f"{FRAGILE_RADIUS} {FRAGILE_HALF_HEIGHT}",
        rgba=".04 .72 .14 1",
        mass="0.045",
        friction="1.1 .02 .001",
        condim="4",
    )
    return ET.tostring(root, encoding="unicode")


class ClutterUnblockingWorld(ExtendedPandaWorld):
    """Precondition clearing task: unblock blue pad before placing target red block."""

    object_body_names = ("red_target", "yellow_blocker", "green_fragile")
    grasp_profile = GraspProfile(0.015, 0.030, 0.037)

    def scene_xml(self, width: int, height: int, timestep: float) -> str:
        return _scene_xml(width, height, timestep, perturbation=getattr(self, "perturbation", None))

    def _reset_objects(self, rng: np.random.Generator) -> None:
        # Red target on left side of bench
        rx = 0.37 + float(rng.uniform(-0.02, 0.02))
        ry = (-0.14 if self.seed % 2 == 0 else 0.14) + float(rng.uniform(-0.02, 0.02))
        adr_r = self.model.joint("red_target_joint").qposadr[0]
        self.data.qpos[adr_r : adr_r + 7] = [rx, ry, float(BLOCK_HALF_SIZE[2]), 1, 0, 0, 0]

        # Yellow blocker sits right inside the blue destination pad!
        yx = BLUE_PAD_CENTER[0] + float(rng.uniform(-0.018, 0.018))
        yy = BLUE_PAD_CENTER[1] + float(rng.uniform(-0.018, 0.018))
        adr_y = self.model.joint("yellow_blocker_joint").qposadr[0]
        self.data.qpos[adr_y : adr_y + 7] = [yx, yy, float(PAD_TOP + BLOCK_HALF_SIZE[2]), 1, 0, 0, 0]

        # Fragile tall cylinder placed in the central lane
        gx = 0.48 + float(rng.uniform(-0.015, 0.015))
        gy = (-0.01 if self.seed % 2 == 0 else 0.01) + float(rng.uniform(-0.015, 0.015))
        adr_g = self.model.joint("green_fragile_joint").qposadr[0]
        self.data.qpos[adr_g : adr_g + 7] = [gx, gy, FRAGILE_HALF_HEIGHT, 1, 0, 0, 0]

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self._initial_positions = self.data.xpos[self._object_ids].copy()
        self._had_grasp = [False, False]
        self._blocker_placed_step: int | None = None
        self._target_started_step: int | None = None
        self._fragile_was_grasped = False
        self._fragile_max_translation = 0.0
        self._fragile_min_upright = 1.0

    def step(self, action: Sequence[float]) -> dict:
        status = super().step(action)
        contacts = self.finger_contacts_by_body()
        aperture = float(np.sum(self.data.qpos[7:9]))
        closing = 0.012 < aperture < 0.065 and self._last_gripper < 0.3
        for idx in range(2):
            self._had_grasp[idx] |= closing and len(contacts[self._object_ids[idx]]) == 2
        # Record first events so a later rearrangement cannot erase an
        # out-of-order grasp or an early push of the red target.
        if self._target_started_step is None:
            moved = np.linalg.norm(self.data.xpos[self._object_ids[0]] - self._initial_positions[0])
            if self._had_grasp[0] or moved > TARGET_MOTION_TOLERANCE:
                self._target_started_step = self.control_steps
        if self._blocker_placed_step is None and self._had_grasp[1]:
            if self._on_pad(1, "purple_pad", PURPLE_PAD_CENTER, contacts)["ok"]:
                self._blocker_placed_step = self.control_steps
        fragile = self._object_ids[2]
        self._fragile_was_grasped |= closing and len(contacts[fragile]) == 2
        self._fragile_max_translation = max(
            self._fragile_max_translation,
            float(np.linalg.norm(self.data.xpos[fragile] - self._initial_positions[2])),
        )
        self._fragile_min_upright = min(
            self._fragile_min_upright,
            float(self.data.xmat[fragile].reshape(3, 3)[2, 2]),
        )
        return status

    def _on_pad(self, index: int, pad_name: str, pad_center: tuple[float, float], contacts: dict[int, set[int]]) -> dict:
        bid = self._object_ids[index]
        pos = self.data.xpos[bid]
        rot = self.data.xmat[bid].reshape(3, 3)
        ext = np.abs(rot) @ BLOCK_HALF_SIZE
        inside = bool(np.all(np.abs(pos[:2] - np.asarray(pad_center)) + ext[:2] <= PAD_HALF_SIZE))
        height_ok = abs(float(pos[2] - ext[2] - PAD_TOP)) < SUPPORT_HEIGHT_TOLERANCE
        pad_geom = self.model.geom(pad_name).id
        obj_geom = self.model.geom(f"{self.object_body_names[index]}_body").id
        support_contact = any(
            {int(c.geom1), int(c.geom2)} == {pad_geom, obj_geom} and c.dist < SUPPORT_CONTACT_DISTANCE
            for c in self.data.contact[: self.data.ncon]
        )
        disp = float(np.linalg.norm(pos[:2] - self._initial_positions[index, :2]))
        released = not bool(contacts[bid])
        ok = bool(inside and height_ok and support_contact and released and self._had_grasp[index] and disp > MIN_DISPLACEMENT)
        return {
            "ok": ok,
            "inside_destination": inside,
            "supported_height": bool(height_ok),
            "support_contact": bool(support_contact),
            "released": released,
            "bilateral_grasp_observed": bool(self._had_grasp[index]),
            "horizontal_displacement_m": round(disp, 5),
            "position": pos.tolist(),
        }

    def evaluate(self) -> dict:
        contacts = self.finger_contacts_by_body()
        yellow_res = self._on_pad(1, "purple_pad", PURPLE_PAD_CENTER, contacts)
        red_res = self._on_pad(0, "blue_pad", BLUE_PAD_CENTER, contacts)
        yellow_off_blue = bool(
            np.linalg.norm(self.data.xpos[self._object_ids[1], :2] - np.asarray(BLUE_PAD_CENTER)) > PAD_HALF_SIZE + 0.02
        )
        fragile_ok = bool(
            self._fragile_max_translation <= FRAGILE_TRANSLATION_LIMIT
            and self._fragile_min_upright >= FRAGILE_UPRIGHT_COS_MIN
            and not self._fragile_was_grasped
        )
        metrics = self.stability_metrics()
        actions = bool(self.control_steps > 100 and self._arm_distance > 0.12 and all(self._had_grasp))
        constraints_ok = self._constraint_violation is None
        in_order = (
            self._blocker_placed_step is not None and self._target_started_step is not None
            and self._blocker_placed_step < self._target_started_step
        )
        success = bool(in_order and yellow_res["ok"] and red_res["ok"] and yellow_off_blue
                       and fragile_ok and metrics["stable"] and actions and constraints_ok)

        progress = (0.45 if yellow_res["ok"] else (0.20 if yellow_off_blue else 0.0)) + (0.45 if in_order and red_res["ok"] else 0.0) + (0.10 if fragile_ok else 0.0)
        return {
            "scoring_version": "lab005-unblock-v2",
            "success": success,
            "progress_score": round(progress, 4),
            **metrics,
            "real_actions": actions,
            "constraints_ok": constraints_ok,
            "constraint_violation": self._constraint_violation,
            "blocker_cleared": yellow_off_blue,
            "order_respected": in_order,
            "blocker_placed_step": self._blocker_placed_step,
            "target_started_step": self._target_started_step,
            "objects": {"yellow_blocker": yellow_res, "red_target": red_res},
            "fragile_cylinder": {
                "undisturbed": fragile_ok,
                "maximum_translation_m": round(self._fragile_max_translation, 5),
                "minimum_upright_cos": round(self._fragile_min_upright, 5),
                "bilateral_grasp_observed": bool(self._fragile_was_grasped),
            },
            "perturbation": self.perturbation,
            "control_steps": self.control_steps,
            "simulated_seconds": self.control_steps * self.dt,
        }


def task_configuration() -> dict:
    return {
        "block_half_size": BLOCK_HALF_SIZE.tolist(),
        "fragile_radius": FRAGILE_RADIUS,
        "fragile_half_height": FRAGILE_HALF_HEIGHT,
        "blue_pad_center": list(BLUE_PAD_CENTER),
        "purple_pad_center": list(PURPLE_PAD_CENTER),
        "pad_half_size": PAD_HALF_SIZE,
        "pad_top": PAD_TOP,
        "fragile_translation_limit": FRAGILE_TRANSLATION_LIMIT,
        "fragile_upright_cos_min": FRAGILE_UPRIGHT_COS_MIN,
    }
