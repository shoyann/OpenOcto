"""Shared Panda tabletop physics and downward-grasp controller.

Scene geometry, object initialization, shape priors and scoring belong to each
scenario. This concrete backend reuses one unchanged MuJoCo/Mink control path.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


class SkillError(ValueError):
    """Recoverable manipulation error containing no simulator object data."""


class PhysicsSafetyError(RuntimeError):
    """An episode must stop; its message contains a nonprivileged category."""


@dataclass(frozen=True)
class GraspProfile:
    """Known shape priors for the downward parallel-gripper skill, in metres."""

    pick_surface_offset: float
    minimum_grasp_height: float
    place_surface_offset: float


def tabletop_root(width: int, height: int, timestep: float, name: str) -> ET.Element:
    root = ET.parse(ASSETS / "panda.xml").getroot()
    root.set("model", name)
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
    return root


class PandaWorld:
    """One Panda tabletop backend, specialized through small scene hooks."""

    object_body_names: tuple[str, ...] = ()
    grasp_profile: GraspProfile
    action_low = (0.10, -0.36, 0.025, 0.0)
    action_high = (0.80, 0.36, 0.60, 1.0)

    @staticmethod
    def scene_xml(width: int, height: int, timestep: float) -> str:
        raise NotImplementedError("A scene must supply its physical XML")

    def _reset_objects(self, rng: np.random.Generator) -> None:
        raise NotImplementedError("A scene must initialize its dynamic objects")

    def __init__(
        self,
        seed: int = 1000,
        width: int = 640,
        height: int = 480,
        timestep: float = 0.005,
        render: bool = True,
    ):
        if not 0.001 <= timestep <= 0.005:
            raise ValueError("Panda world timestep must be in [.001, .005] seconds")
        self.width, self.height = width, height
        self.model = mujoco.MjModel.from_xml_string(self.scene_xml(width, height, timestep))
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
        self._object_ids = [self.model.body(name).id for name in self.object_body_names]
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
        self._reset_objects(rng)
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
            # Known shape dimensions come from the scenario, never object identity or pose.
            center = p.copy()
            center[2] -= self.grasp_profile.pick_surface_offset
            center[2] = max(self.grasp_profile.minimum_grasp_height, center[2])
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
            target[2] += self.grasp_profile.place_surface_offset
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
            # Limit peak Cartesian speed while carrying an object. Quintic easing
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
        self._stability.append(self.data.xpos[self._object_ids].copy())
        self._orientation_stability.append(self.data.xquat[self._object_ids].copy())
        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError("nonfinite_physics_state")
        self._validate_physical_constraints()
        return self.public_status()


    def _validate_physical_constraints(self) -> None:
        """Permitted privileged safety validation, never a localization source."""
        for pos in self.data.xpos[self._object_ids]:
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


    def stability_metrics(self) -> dict:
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
        return {"stable": bool(stable), "position_excursion_m": position_excursion, "orientation_excursion_rad": orientation_excursion}

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


    def __enter__(self) -> "PandaWorld":
        return self


    def __exit__(self, *_: object) -> None:
        self.close()
