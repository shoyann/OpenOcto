"""LAB-001: real MuJoCo Panda manipulation, separate public and evaluator paths.

The upstream Panda MJCF is unmodified on disk. Scene construction adds a calibrated
camera, primitive lab assets and a gripper site. Only reset writes object qpos;
all episode motion is actuator forces integrated by ``mj_step``.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Sequence
import math
import xml.etree.ElementTree as ET

import mink
import mujoco
import numpy as np

from openocto.perception import CameraCalibration, RGBDFrame

ASSETS = Path(__file__).parent / "assets" / "panda"
MENAGERIE_COMMIT = "f3b6013629c7b94f8ee93fd977b161fa8350f9bc"
HOME = np.array([0, -0.45, 0, -2.15, 0, 1.72, 0.7854])
VIAL_HEIGHT = 0.075
VIAL_RADIUS = 0.018
TRAYS = ((0.62, -0.17), (0.62, 0.17))


class SkillError(ValueError):
    """Recoverable public manipulation error with no simulator object data."""


class PhysicsSafetyError(RuntimeError):
    """An episode must stop; message only contains a nonprivileged category."""


def _scene_xml(width: int, height: int, timestep: float) -> str:
    root = ET.parse(ASSETS / "panda.xml").getroot()
    root.set("model", "OpenOcto LAB-001")
    root.find("compiler").set("meshdir", str(ASSETS / "assets"))
    root.find("option").set("timestep", str(timestep))
    root.find("option").set("iterations", "80")
    # Extra free joints change nq. Initial conditions are reset explicitly below.
    root.remove(root.find("keyframe"))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(
        visual, "global", offwidth=str(width), offheight=str(height), azimuth="130", elevation="-32"
    )
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(visual, "headlight", ambient="0.25 0.25 0.25", diffuse="0.4 0.4 0.4")
    body = root.find("worldbody")
    body.find("light").set("diffuse", ".35 .35 .35")
    ET.SubElement(body, "light", pos="0.5 -0.5 1.5", dir="0 0 -1", diffuse="0.45 0.45 0.45")
    ET.SubElement(body, "camera", name="rgbd", pos="0.43 0 1.80", quat="1 0 0 0", fovy="25")
    ET.SubElement(
        body, "geom", name="floor", type="plane", size="2 2 .05", pos="0 0 -.75", rgba=".18 .21 .24 1"
    )
    ET.SubElement(
        body,
        "geom",
        name="workbench",
        type="box",
        pos=".34 0 -.035",
        size=".52 .40 .035",
        rgba=".72 .76 .78 1",
        friction="1 .01 .001",
    )
    for x in (-0.1, 0.75):
        for y in (-0.33, 0.33):
            ET.SubElement(
                body, "geom", type="box", pos=f"{x} {y} -.40", size=".025 .025 .35", rgba=".28 .31 .34 1"
            )
    hand = body.find(".//body[@name='hand']")
    ET.SubElement(hand, "site", name="grip_center", pos="0 0 .1034", size=".003", rgba="0 1 0 0")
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


class LabWorld:
    """One genuine physical scene; use public_status/observe_rgbd for policies."""

    def __init__(
        self,
        seed: int = 1000,
        width: int = 640,
        height: int = 480,
        timestep: float = 0.005,
        render: bool = True,
    ):
        if not 0.001 <= timestep <= 0.005:
            raise ValueError("LAB-001 timestep must be in [.001, .005] seconds")
        self.width, self.height = width, height
        self.model = mujoco.MjModel.from_xml_string(_scene_xml(width, height, timestep))
        self.data = mujoco.MjData(self.model)
        self.dt = timestep
        self.renderer = mujoco.Renderer(self.model, height=height, width=width) if render else None
        self._configuration = mink.Configuration(self.model)
        self._frame_task = mink.FrameTask(
            "grip_center", "site", position_cost=1.0, orientation_cost=0.25, lm_damping=1e-5
        )
        self._posture_task = mink.PostureTask(self.model, cost=1e-4)
        self._limits = [mink.ConfigurationLimit(self.model)]
        self._site = self.model.site("grip_center").id
        self._camera = self.model.camera("rgbd").id
        self._sample_ids = [self.model.body(f"sample_{i}").id for i in range(2)]
        self._finger_bodies = {self.model.body("left_finger").id, self.model.body("right_finger").id}
        self._robot_bodies = self._finger_bodies | {
            self.model.body(name).id
            for name in ("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand")
        }
        self._unsafe_arm_bodies = {
            self.model.body(name).id
            for name in ("link2", "link3", "link4", "link5", "link6", "link7", "hand")
        }
        self._stability: deque[np.ndarray] = deque(maxlen=max(2, round(0.5 / timestep)))
        self._orientation_stability: deque[np.ndarray] = deque(maxlen=self._stability.maxlen)
        self._last_goal = np.zeros(3)
        self._last_gripper = 1.0
        self._skill_start_steps = 0
        self._max_lift = 0.0
        self._constraint_violation: str | None = None
        self.reset(seed)

    def reset(self, seed: int) -> None:
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = HOME
        self.data.qpos[7:9] = 0.04
        self.data.ctrl[:7] = HOME
        self.data.ctrl[7] = 255
        self._configuration.update(self.data.qpos)
        self._posture_task.set_target_from_configuration(self._configuration)
        self._frame_task.set_target(mink.SE3(np.array([0.0, 1.0, 0.0, 0.0, 0.23, 0.0, 0.36])))
        for _ in range(50):
            velocity = mink.solve_ik(
                self._configuration,
                [self._frame_task, self._posture_task],
                self.dt,
                solver="daqp",
                damping=1e-5,
                limits=self._limits,
            )
            self._configuration.integrate_inplace(velocity, self.dt)
        self.data.qpos[:7] = self._configuration.q[:7]
        self.data.ctrl[:7] = self.data.qpos[:7]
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
        mujoco.mj_forward(self.model, self.data)
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        # Initialization settling is explicitly outside the trial action budget.
        self.initialization_steps = 100
        self.data.time = 0
        self.control_steps = 0
        self._stability.clear()
        self._orientation_stability.clear()
        self._configuration.update(self.data.qpos)
        self._posture_task.set_target_from_configuration(self._configuration)
        self._last_goal = self.data.site_xpos[self._site].copy()
        self._last_gripper = 1.0
        self._skill_start_steps = 0
        self._arm_distance = 0.0
        self._max_lift = 0.0
        self._constraint_violation = None

    def public_status(self) -> dict:
        return {
            "eef_pos": self.data.site_xpos[self._site].tolist(),
            "joint_pos": self.data.qpos[:7].tolist(),
            "gripper": [float(np.clip(np.sum(self.data.qpos[7:9]) / 0.08, 0, 1))],
            "sim_time": float(self.control_steps * self.dt),
            "control_steps": self.control_steps,
        }

    def observe_rgbd(self) -> RGBDFrame:
        if self.renderer is None:
            raise RuntimeError("Rendering was disabled for this world")
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera="rgbd")
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera="rgbd")
        depth = self.renderer.render().copy().astype(np.float32)
        self.renderer.disable_depth_rendering()
        rotation = self.data.cam_xmat[self._camera].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = rotation
        world_from_camera[:3, 3] = self.data.cam_xpos[self._camera]
        focal = 0.5 * self.height / math.tan(math.radians(self.model.cam_fovy[self._camera]) / 2)
        calibration = CameraCalibration(
            width=self.width,
            height=self.height,
            fx=focal,
            fy=focal,
            cx=(self.width - 1) / 2,
            cy=(self.height - 1) / 2,
            world_from_camera=world_from_camera,
        )
        return RGBDFrame(rgb=rgb, depth=depth, calibration=calibration)

    def render(self) -> np.ndarray:
        return self.observe_rgbd().rgb

    def plan_skill(self, operation: str, surface_xyz: Sequence[float] | None = None) -> np.ndarray:
        start = self.data.site_xpos[self._site].copy()
        self._skill_start_steps = self.control_steps
        if operation in ("observe", "observe_scene", "status", "get_robot_status"):
            return np.array([[*start, self._last_gripper]])
        if operation in ("finish", "settle"):
            return np.tile([*start, self._last_gripper], (round(2 / self.dt), 1))
        if operation not in ("pick", "place"):
            raise SkillError("unsupported_operation")
        if surface_xyz is None or len(surface_xyz) != 3 or not np.isfinite(surface_xyz).all():
            raise SkillError("invalid_target: a finite grounded surface point is required")
        p = np.asarray(surface_xyz, dtype=float)
        if not (0.26 <= p[0] <= 0.74 and abs(p[1]) <= 0.30 and -0.005 <= p[2] <= 0.18):
            raise SkillError("target_outside_workspace: choose a reachable workbench surface")
        if operation == "pick":
            if self.skill_result("status")["grasp_detected"]:
                raise SkillError("gripper_occupied: place the held item first")
            # Both containers share known dimensions; identity is never consulted.
            center = p.copy()
            center[2] -= 0.030
            center[2] = max(0.035, center[2])
            approach = center.copy()
            approach[2] = 0.24
            lift = center.copy()
            lift[2] = 0.26
            waypoints = [
                (np.array([*start[:2], max(0.24, start[2])]), 1.0, 1.0),
                (approach, 1.0, 1.5),
                (center, 1.0, 1.8),
                (center, 0.0, 0.8),
                (lift, 0.0, 2.0),
                (lift, 0.0, 0.3),
            ]
        else:
            if not self.skill_result("status")["grasp_detected"]:
                raise SkillError("empty_gripper: observe and pick an item before placing")
            target = p.copy()
            # The grasped body settles against the finger pads below the site.
            # Release just above the tray floor, avoiding forced compression.
            target[2] += 0.047
            approach = target.copy()
            approach[2] = 0.26
            retreat = target.copy()
            retreat[2] = 0.28
            home = np.array([0.30, 0.0, 0.37])
            waypoints = [
                (np.array([*start[:2], max(0.26, start[2])]), 0.0, 0.7),
                (approach, 0.0, 1.8),
                (target, 0.0, 1.8),
                (target, 1.0, 0.7),
                (retreat, 1.0, 1.5),
                (home, 1.0, 1.5),
                (home, 1.0, 0.6),
            ]
        rows = []
        previous = start
        previous_gripper = self._last_gripper
        for target, opening, duration in waypoints:
            # Limit peak Cartesian speed while carrying a vial. Quintic easing
            # has peak derivative 1.875, so this is a physical path-speed bound.
            if opening < 0.3 and previous_gripper < 0.3:
                duration = max(duration, 1.875 * float(np.linalg.norm(target - previous)) / 0.12)
            n = max(1, round(duration / self.dt))
            # Quintic easing keeps velocity and acceleration continuous at stops.
            t = np.linspace(0, 1, n + 1)[1:]
            s = 10 * t**3 - 15 * t**4 + 6 * t**5
            xyz = previous + s[:, None] * (target - previous)
            grip = previous_gripper + s * (opening - previous_gripper)
            rows.append(np.column_stack((xyz, grip)))
            previous, previous_gripper = target, opening
        return np.concatenate(rows).astype(np.float32)

    def step(self, action: Sequence[float]) -> dict:
        a = np.asarray(action, dtype=float)
        if a.shape != (4,) or not np.isfinite(a).all():
            raise SkillError("invalid_control")
        if not (0.10 <= a[0] <= 0.80 and abs(a[1]) <= 0.36 and 0.025 <= a[2] <= 0.60 and 0 <= a[3] <= 1):
            raise SkillError("control_outside_safety_envelope")
        self._last_goal = a[:3].copy()
        self._last_gripper = float(a[3])
        # Mink solves kinematics on a separate configuration, never the physics
        # state. Only actuator controls below change real robot motion.
        self._configuration.update(self.data.qpos)
        self._frame_task.set_target(mink.SE3(np.r_[0.0, 1.0, 0.0, 0.0, a[:3]]))
        for _ in range(4):
            velocity = mink.solve_ik(
                self._configuration,
                [self._frame_task, self._posture_task],
                self.dt,
                solver="daqp",
                damping=1e-5,
                limits=self._limits,
            )
            self._configuration.integrate_inplace(velocity, self.dt)
            if np.linalg.norm(self._frame_task.compute_error(self._configuration)) < 0.0005:
                break
        # Cartesian path smoothing and joint target-rate limits prevent jumps.
        self.data.ctrl[:7] = np.clip(
            self._configuration.q[:7], self.data.ctrl[:7] - 0.012, self.data.ctrl[:7] + 0.012
        )
        self.data.ctrl[7] = float(a[3] * 255)
        old = self.data.qpos[:7].copy()
        mujoco.mj_step(self.model, self.data)
        self.control_steps += 1
        self._arm_distance += float(np.linalg.norm(self.data.qpos[:7] - old))
        self._stability.append(self.data.xpos[self._sample_ids].copy())
        self._orientation_stability.append(self.data.xquat[self._sample_ids].copy())
        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError("nonfinite_physics_state")
        self._validate_physical_constraints()
        return self.public_status()

    def _validate_physical_constraints(self) -> None:
        """Permitted privileged safety validation, never a localization source."""
        for pos in self.data.xpos[self._sample_ids]:
            if not (-0.18 <= pos[0] <= 0.86 and abs(pos[1]) <= 0.40 and pos[2] >= -0.015):
                self._constraint_violation = "object_left_workbench"
        for contact in self.data.contact[: self.data.ncon]:
            b1, b2 = (int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
            # Gripper contact is intended. The pedestal intersects its mounting
            # bench by design. Other arm geometry must not penetrate lab assets.
            external_arm = (b1 in self._unsafe_arm_bodies and b2 not in self._robot_bodies) or (
                b2 in self._unsafe_arm_bodies and b1 not in self._robot_bodies
            )
            if external_arm and contact.dist < -0.003:
                self._constraint_violation = "unsafe_arm_contact"
        if self._constraint_violation is not None:
            raise PhysicsSafetyError("safety_constraint_violation")

    def skill_result(self, operation: str) -> dict:
        # Contact sensing exposes occupied fingers, not the contacted object's
        # name, color, pose, or semantic identity.
        contacts: dict[int, set[int]] = {}
        for contact in self.data.contact[: self.data.ncon]:
            b1, b2 = (int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
            if b1 in self._finger_bodies and b2 not in self._robot_bodies and self.model.body_dofnum[b2] > 0:
                contacts.setdefault(b2, set()).add(b1)
            if b2 in self._finger_bodies and b1 not in self._robot_bodies and self.model.body_dofnum[b1] > 0:
                contacts.setdefault(b1, set()).add(b2)
        aperture = float(np.sum(self.data.qpos[7:9]))
        held = (
            any(len(fingers) == 2 for fingers in contacts.values())
            and 0.012 < aperture < 0.065
            and self._last_gripper < 0.3
        )
        error = float(np.linalg.norm(self.data.site_xpos[self._site] - self._last_goal))
        code = (
            "grasp_detected"
            if operation == "pick" and held
            else "empty_gripper"
            if operation == "pick"
            else "motion_complete"
        )
        if error > 0.035:
            code = "position_not_reached"
        return {
            "code": code,
            "grasp_detected": bool(held),
            "aperture": aperture,
            "position_error": error,
            "control_steps": self.control_steps - self._skill_start_steps,
        }

    def evaluate(self) -> dict:
        """Privileged scorer only; never include this result in agent feedback."""
        history = np.asarray(self._stability)
        orientations = np.asarray(self._orientation_stability)
        position_excursion = float(np.max(np.ptp(history, axis=0))) if len(history) else None
        orientation_excursion = None
        if len(orientations):
            # Quaternion sign is arbitrary. Compare every pair in the trailing
            # window, not just endpoints, so oscillations and passing spins fail.
            dots = np.abs(np.einsum("tij,sij->its", orientations, orientations))
            orientation_excursion = float(np.max(2 * np.arccos(np.clip(dots, 0, 1))))
        stable = (
            len(history) == self._stability.maxlen
            and len(orientations) == self._orientation_stability.maxlen
            and position_excursion < 0.002
            and orientation_excursion < 0.05
        )
        items = []
        for i, body_id in enumerate(self._sample_ids):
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

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def __enter__(self) -> "LabWorld":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
