"""LAB-001 vial sorting; original V0.1 geometry, layouts and scoring preserved."""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np

from openocto.worlds.panda import (
    ASSETS as ASSETS, HOME as HOME, MENAGERIE_COMMIT as MENAGERIE_COMMIT,
    GraspProfile, PandaWorld, PhysicsSafetyError as PhysicsSafetyError,
    SkillError as SkillError, tabletop_root,
)

VIAL_HEIGHT = 0.075
VIAL_RADIUS = 0.018
TRAYS = ((0.62, -0.17), (0.62, 0.17))


def _scene_xml(width: int, height: int, timestep: float) -> str:
    root = tabletop_root(width, height, timestep, "OpenOcto LAB-001")
    body = root.find("worldbody")
    for i, (x, y) in enumerate(TRAYS):
        rgba = ".72 .065 .065 1" if i == 0 else ".055 .20 .80 1"
        tray = ET.SubElement(body, "body", name=f"tray_{i}", pos=f"{x} {y} 0")
        ET.SubElement(
            tray,
            "geom",
            name=f"tray_{i}_base",
            type="box",
            pos="0 0 .008",
            size=".075 .075 .008",
            rgba=rgba,
            friction="1 .02 .001",
        )
        for j, (pos, size) in enumerate(
            (
                (".079 0 .027", ".004 .083 .027"),
                ("-.079 0 .027", ".004 .083 .027"),
                ("0 .079 .027", ".075 .004 .027"),
                ("0 -.079 .027", ".075 .004 .027"),
            )
        ):
            ET.SubElement(tray, "geom", name=f"tray_{i}_wall_{j}", type="box", pos=pos, size=size, rgba=rgba)
    for i in range(2):
        vial = ET.SubElement(body, "body", name=f"sample_{i}", pos=f".4 {-0.13 if i == 0 else 0.13} .0375")
        ET.SubElement(vial, "freejoint", name=f"sample_{i}_joint")
        ET.SubElement(
            vial,
            "geom",
            name=f"sample_{i}_body",
            type="cylinder",
            size=".018 .0325",
            pos="0 0 -.005",
            rgba=".86 .87 .82 1",
            mass=".055",
            friction="1.3 .02 .002",
            condim="4",
        )
        rgba = ".88 .025 .025 1" if i == 0 else ".025 .15 .92 1"
        ET.SubElement(
            vial,
            "geom",
            name=f"sample_{i}_cap",
            type="cylinder",
            size=".019 .005",
            pos="0 0 .0325",
            rgba=rgba,
            mass=".008",
            friction="1.3 .02 .002",
            condim="4",
        )
    return ET.tostring(root, encoding="unicode")


class LabWorld(PandaWorld):
    """Original two-vial sorting world behind the shared Panda control path."""

    object_body_names = ("sample_0", "sample_1")
    grasp_profile = GraspProfile(0.030, 0.035, 0.047)
    scene_xml = staticmethod(_scene_xml)

    def _reset_objects(self, rng: np.random.Generator) -> None:
        # Swap left/right order independently from color identity. This is reset
        # setup only and is never exposed through public observations.
        order = rng.permutation(2)
        for i in range(2):
            adr = self.model.joint(f"sample_{i}_joint").qposadr[0]
            self.data.qpos[adr : adr + 7] = [
                0.38 + rng.uniform(-0.025, 0.025),
                (-0.13 if order[i] == 0 else 0.13) + rng.uniform(-0.025, 0.025),
                0.0375,
                1,
                0,
                0,
                0,
            ]

    def evaluate(self) -> dict:
        """Privileged scorer only; never include this result in agent feedback."""
        metrics = self.stability_metrics()
        stable = metrics["stable"]
        position_excursion = metrics["position_excursion_m"]
        orientation_excursion = metrics["orientation_excursion_rad"]
        items = []
        for i, body_id in enumerate(self._object_ids):
            pos = self.data.xpos[body_id]
            x, y = TRAYS[i]
            inside = abs(pos[0] - x) <= 0.075 - VIAL_RADIUS and abs(pos[1] - y) <= 0.075 - VIAL_RADIUS
            supported_height = abs(pos[2] - (0.016 + VIAL_HEIGHT / 2)) < 0.009
            upright = float(self.data.xmat[body_id].reshape(3, 3)[2, 2]) > 0.95
            dof = self.model.joint(f"sample_{i}_joint").dofadr[0]
            linear_speed = float(np.linalg.norm(self.data.qvel[dof : dof + 3]))
            angular_speed = float(np.linalg.norm(self.data.qvel[dof + 3 : dof + 6]))
            items.append(
                {
                    "identity": "red" if i == 0 else "blue",
                    "position": pos.tolist(),
                    "matching_tray": bool(inside and supported_height),
                    "upright": bool(upright),
                    "linear_speed": linear_speed,
                    "angular_speed": angular_speed,
                }
            )
        actions = self.control_steps > 100 and self._arm_distance > 0.10
        constraints_ok = self._constraint_violation is None
        return {
            "scoring_version": "lab001-stability-v2",
            "success": bool(
                stable
                and actions
                and constraints_ok
                and all(x["matching_tray"] and x["upright"] for x in items)
            ),
            "stable": stable,
            "position_excursion_m": position_excursion,
            "orientation_excursion_rad": orientation_excursion,
            "real_actions": bool(actions),
            "objects": items,
            "constraints_ok": constraints_ok,
            "constraint_violation": self._constraint_violation,
            "control_steps": self.control_steps,
            "simulated_seconds": self.control_steps * self.dt,
        }
