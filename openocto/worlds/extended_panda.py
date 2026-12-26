"""Extended Panda tabletop world with multi-camera, adaptive stacking, push skills, and perturbations.

Strictly subclasses PandaWorld without altering LAB-001/002/003 physics or fingerprints.
"""
from __future__ import annotations

from functools import cached_property
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from openocto.worlds.panda import PandaWorld, SkillError, tabletop_root
from openocto.worlds.perturbations import look_at_quat, sample_perturbation


def extended_tabletop_root(
    width: int,
    height: int,
    timestep: float,
    name: str,
    *,
    perturbation: dict[str, Any] | None = None,
) -> ET.Element:
    """Build tabletop XML with auxiliary perspective + wrist cameras and optional visual perturbations."""
    root = tabletop_root(width, height, timestep, name)
    body = root.find("worldbody")

    # Apply deterministic lighting / camera perturbation if active
    if perturbation and perturbation.get("profile", "nominal") != "nominal":
        scale = float(perturbation.get("lighting_scale", 1.0))
        ambient_delta = float(perturbation.get("ambient_delta", 0.0))
        headlight = root.find("./visual/headlight")
        if headlight is not None:
            amb = float(np.clip(0.25 + ambient_delta, 0.08, 0.55))
            diff = float(np.clip(0.40 * scale, 0.15, 0.85))
            headlight.set("ambient", f"{amb:.3f} {amb:.3f} {amb:.3f}")
            headlight.set("diffuse", f"{diff:.3f} {diff:.3f} {diff:.3f}")
        for light in body.findall("light"):
            vals = [float(x) for x in light.get("diffuse", "0.4 0.4 0.4").split()]
            scaled = [float(np.clip(v * scale, 0.10, 0.90)) for v in vals]
            light.set("diffuse", " ".join(f"{v:.3f}" for v in scaled))
        offset = perturbation.get("camera_offset_m", [0.0, 0.0, 0.0])
        cam = body.find("./camera[@name='rgbd']")
        if cam is not None and len(offset) == 3:
            base_pos = [float(x) for x in cam.get("pos", "0.43 0 1.80").split()]
            new_pos = [base_pos[i] + float(offset[i]) for i in range(3)]
            cam.set("pos", " ".join(f"{v:.4f}" for v in new_pos))

    # Add 3/4 perspective camera for 3D stacking height & occlusion clarity
    iso_pos = (0.98, -0.58, 0.62)
    iso_quat = look_at_quat(iso_pos, (0.48, 0.0, 0.05))
    ET.SubElement(
        body,
        "camera",
        name="front_iso",
        pos=f"{iso_pos[0]} {iso_pos[1]} {iso_pos[2]}",
        quat=iso_quat,
        fovy="34",
    )

    # Add eye-in-hand wrist camera mounted on the Panda hand link
    hand = body.find(".//body[@name='hand']")
    if hand is not None:
        # Hand +Z points toward the fingertips; camera looks along -Z, so rotate 180 deg around X
        ET.SubElement(
            hand,
            "camera",
            name="wrist_rgb",
            pos="0.055 0 0.025",
            quat="0 1 0 0",
            fovy="52",
        )
    return root


def add_hazard_volume(body: ET.Element, name: str, center, half_size, height: float) -> None:
    """Invisible, non-colliding volume used only for exact MuJoCo distance queries."""
    ET.SubElement(
        body, "geom", name=name, type="box",
        pos=f"{center[0]} {center[1]} {height / 2}",
        size=f"{half_size[0]} {half_size[1]} {height / 2}",
        rgba="0 0 0 0", contype="0", conaffinity="0",
    )


class ExtendedPandaWorld(PandaWorld):
    """PandaWorld with multi-camera rendering, adaptive lift clearance, push skill, and perturbations."""

    push_height: float = 0.036
    push_approach_backoff: float = 0.065
    push_speed: float = 0.11
    place_retreat_height: float = 0.0
    extra_cameras: tuple[str, ...] = ("front_iso",)

    def __init__(
        self,
        seed: int = 1000,
        width: int = 640,
        height: int = 480,
        timestep: float = 0.005,
        render: bool = True,
        perturbation_profile: str = "nominal",
    ):
        self.perturbation_profile = perturbation_profile
        self.perturbation = sample_perturbation(perturbation_profile, seed)
        super().__init__(seed=seed, width=width, height=height, timestep=timestep, render=render)
        self._apply_physics_perturbation()

    def _apply_physics_perturbation(self) -> None:
        """Apply deterministic friction/mass perturbations to dynamic object bodies/geoms."""
        if self.perturbation_profile == "nominal":
            return
        friction_scale = float(self.perturbation.get("friction_scale", 1.0))
        mass_scale = float(self.perturbation.get("mass_scale", 1.0))
        obj_body_set = set(self._object_ids)
        if mass_scale != 1.0:
            for bid in self._object_ids:
                self.model.body_mass[bid] *= mass_scale
                self.model.body_inertia[bid] *= mass_scale
        if friction_scale != 1.0:
            for gid in range(self.model.ngeom):
                if int(self.model.geom_bodyid[gid]) in obj_body_set:
                    self.model.geom_friction[gid, 0] *= friction_scale
        mujoco.mj_forward(self.model, self.data)

    def observe_camera(self, camera_name: str) -> np.ndarray:
        if self.renderer is None:
            raise RuntimeError("Rendering was disabled for this world")
        self.renderer.disable_depth_rendering()
        self.renderer.update_scene(self.data, camera=camera_name)
        return self.renderer.render().copy()

    def observe_multiview(self) -> dict[str, np.ndarray]:
        views = {"rgb": self.observe_rgbd().rgb}
        for cam in self.extra_cameras:
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam) >= 0:
                views[cam] = self.observe_camera(cam)
        return views

    def finger_contacts_by_body(self) -> dict[int, set[int]]:
        """Privileged per-object bilateral finger contact lookup (never exposed publicly)."""
        contacts = {body: set() for body in self._object_ids}
        for contact in self.data.contact[: self.data.ncon]:
            b1, b2 = (int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
            if b1 in self._finger_bodies and b2 in contacts:
                contacts[b2].add(b1)
            if b2 in self._finger_bodies and b1 in contacts:
                contacts[b1].add(b2)
        return contacts

    @cached_property
    def _gripper_geoms(self) -> tuple[int, ...]:
        bodies = self._finger_bodies | {self.model.body("hand").id}
        return tuple(
            gid for gid, bid in enumerate(self.model.geom_bodyid)
            if bid in bodies and (self.model.geom_contype[gid] or self.model.geom_conaffinity[gid])
        )

    def hazard_clearance(self, volume_name: str) -> float:
        """Minimum distance to the grip site or any hand/finger collision shape."""
        gid = self.model.geom(volume_name).id
        delta = np.abs(self.data.site_xpos[self._site] - self.data.geom_xpos[gid])
        clearance = float(np.linalg.norm(np.maximum(delta - self.model.geom_size[gid], 0.0)))
        for gripper_geom in self._gripper_geoms:
            distance = mujoco.mj_geomDistance(
                self.model, self.data, gid, gripper_geom, clearance, None
            )
            if distance <= 0:
                # MuJoCo can return zero on degenerate mesh distance queries
                # even when the world-space bounding boxes are disjoint.
                local_box = self.model.geom_aabb[gripper_geom]
                rotation = self.data.geom_xmat[gripper_geom].reshape(3, 3)
                center = self.data.geom_xpos[gripper_geom] + rotation @ local_box[:3]
                extents = np.abs(rotation) @ local_box[3:]
                gap = np.abs(center - self.data.geom_xpos[gid]) - extents - self.model.geom_size[gid]
                distance = float(np.linalg.norm(np.maximum(gap, 0.0)))
                if distance == 0:
                    return 0.0
            clearance = min(clearance, distance)
        return float(clearance)

    def _interpolate_waypoints(self, start: np.ndarray, waypoints: list[tuple[np.ndarray, float, float]]) -> np.ndarray:
        rows = []
        previous = start
        previous_gripper = self._last_gripper
        for target, opening, duration in waypoints:
            if opening < 0.3 and previous_gripper < 0.3:
                duration = max(duration, 1.875 * float(np.linalg.norm(target - previous)) / 0.12)
            n = max(1, round(duration / self.dt))
            t = np.linspace(0, 1, n + 1)[1:]
            s = 10 * t**3 - 15 * t**4 + 6 * t**5
            xyz = previous + s[:, None] * (target - previous)
            grip = previous_gripper + s * (opening - previous_gripper)
            rows.append(np.column_stack((xyz, grip)))
            previous, previous_gripper = target, opening
        return np.concatenate(rows).astype(np.float32)

    def plan_skill(self, operation: str, surface_xyz: Any = None) -> np.ndarray:
        start = self.data.site_xpos[self._site].copy()
        self._skill_start_steps = self.control_steps
        if operation == "push":
            if self.skill_result("status")["grasp_detected"]:
                raise SkillError("gripper_occupied: place the held item before pushing")
            if not (isinstance(surface_xyz, (tuple, list)) and len(surface_xyz) == 2):
                raise SkillError("push requires a (start_xyz, end_xyz) pair of grounded surface points")
            p0 = np.asarray(surface_xyz[0], dtype=float)
            p1 = np.asarray(surface_xyz[1], dtype=float)
            if p0.shape != (3,) or p1.shape != (3,) or not (np.isfinite(p0).all() and np.isfinite(p1).all()):
                raise SkillError("invalid_push_targets")
            for p in (p0, p1):
                if not (0.24 <= p[0] <= 0.74 and abs(p[1]) <= 0.30 and -0.005 <= p[2] <= 0.20):
                    raise SkillError("target_outside_workspace: choose reachable workbench points for push")
            delta_xy = p1[:2] - p0[:2]
            dist = float(np.linalg.norm(delta_xy))
            if dist < 0.02:
                raise SkillError("push_distance_too_short: select distinct start and end points")
            direction = delta_xy / dist
            # Start behind the object along the push vector, drive through to the goal
            entry_xy = np.clip(
                p0[:2] - direction * self.push_approach_backoff,
                [0.14, -0.33],
                [0.76, 0.33],
            )
            push_z = float(np.clip(self.push_height, 0.028, 0.12))
            entry_high = np.array([entry_xy[0], entry_xy[1], 0.24])
            entry_low = np.array([entry_xy[0], entry_xy[1], push_z])
            # Stop pusher just short of center so object center reaches p1
            drive_end_xy = np.clip(p1[:2] - direction * 0.032, [0.14, -0.33], [0.76, 0.33])
            drive_end = np.array([drive_end_xy[0], drive_end_xy[1], push_z])
            retreat = np.array([drive_end_xy[0], drive_end_xy[1], 0.26])
            home = np.array([0.30, 0.0, 0.37])
            push_dur = max(1.4, float(np.linalg.norm(drive_end - entry_low)) / self.push_speed)
            waypoints = [
                (np.array([*start[:2], max(0.24, start[2])]), 0.0, 0.8),
                (entry_high, 0.0, 1.4),
                (entry_low, 0.0, 1.2),
                (drive_end, 0.0, push_dur),
                (retreat, 0.0, 1.0),
                (home, 1.0, 1.3),
                (home, 1.0, 0.4),
            ]
            return self._interpolate_waypoints(start, waypoints)

        if operation in ("pick", "place") and surface_xyz is not None:
            # Adaptive vertical clearance for multi-layer stacking (e.g., LAB-004 3-tier tower)
            p = np.asarray(surface_xyz, dtype=float)
            high_retreat = operation == "place" and self.place_retreat_height > 0.0
            if p.shape == (3,) and np.isfinite(p).all() and (p[2] > 0.075 or high_retreat):
                if not (0.26 <= p[0] <= 0.74 and abs(p[1]) <= 0.30 and -0.005 <= p[2] <= 0.28):
                    raise SkillError("target_outside_workspace: choose a reachable workbench surface")
                clearance = float(min(0.42, max(0.28, p[2] + 0.16)))
                if operation == "pick":
                    if self.skill_result("status")["grasp_detected"]:
                        raise SkillError("gripper_occupied: place the held item first")
                    center = p.copy()
                    center[2] = max(self.grasp_profile.minimum_grasp_height, center[2] - self.grasp_profile.pick_surface_offset)
                    approach = np.array([center[0], center[1], clearance])
                    lift = np.array([center[0], center[1], min(0.44, clearance + 0.02)])
                    waypoints = [
                        (np.array([*start[:2], max(clearance, start[2])]), 1.0, 1.0),
                        (approach, 1.0, 1.5),
                        (center, 1.0, 1.8),
                        (center, 0.0, 0.8),
                        (lift, 0.0, 1.8),
                        (lift, 0.0, 0.3),
                    ]
                    return self._interpolate_waypoints(start, waypoints)
                if not self.skill_result("status")["grasp_detected"]:
                    raise SkillError("empty_gripper: observe and pick an item before placing")
                target = p.copy()
                target[2] += self.grasp_profile.place_surface_offset
                approach = np.array([target[0], target[1], clearance])
                retreat_z = min(0.45, max(clearance + 0.02, self.place_retreat_height))
                retreat = np.array([target[0], target[1], retreat_z])
                home = np.array([0.30, 0.0, 0.39])
                waypoints = [
                    (np.array([*start[:2], max(clearance, start[2])]), 0.0, 0.8),
                    (approach, 0.0, 1.8),
                    (target, 0.0, 1.8),
                    (target, 1.0, 0.7),
                    (retreat, 1.0, 1.4),
                    (home, 1.0, 1.4),
                    (home, 1.0, 0.5),
                ]
                return self._interpolate_waypoints(start, waypoints)

        return super().plan_skill(operation, surface_xyz)
