"""Multi-robot specification registry decoupling benchmark tasks from a single arm model.

Ships with the vendored, physically validated Franka Emika Panda (7-DOF) plus
standard specification profiles and custom MJCF robot arm registration hooks so
labs can benchmark UR5e, xArm7, Kinova Gen3, SO-101, or Piper arms under the
same scenario protocol and physics fingerprint pipeline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from openocto.worlds.panda import ASSETS as PANDA_ASSETS


@dataclass(frozen=True)
class RobotSpec:
    id: str
    name: str
    manufacturer: str
    dof: int
    gripper_type: str
    max_gripper_width_m: float
    reach_radius_m: float
    workspace_low: tuple[float, float, float]
    workspace_high: tuple[float, float, float]
    home_qpos: tuple[float, ...]
    ee_site: str
    supported_skills: tuple[str, ...]
    status: str  # "builtin_verified" | "adapter_ready" | "custom_mjcf"
    mjcf_path: str | None = None
    notes: str = ""

    def public_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["mjcf_available"] = bool(self.mjcf_path and Path(self.mjcf_path).is_file())
        data.pop("mjcf_path", None)
        return data


_ROBOTS: dict[str, RobotSpec] = {
    "franka_panda": RobotSpec(
        id="franka_panda",
        name="Franka Emika Panda",
        manufacturer="Franka Robotics (MuJoCo Menagerie)",
        dof=7,
        gripper_type="parallel_jaw",
        max_gripper_width_m=0.080,
        reach_radius_m=0.855,
        workspace_low=(0.10, -0.36, 0.025),
        workspace_high=(0.80, 0.36, 0.60),
        home_qpos=(0.0, -0.45, 0.0, -2.15, 0.0, 1.72, 0.7854),
        ee_site="grip_center",
        supported_skills=("pick", "place", "push", "observe", "status", "finish"),
        status="builtin_verified",
        mjcf_path=str(PANDA_ASSETS / "panda.xml"),
        notes="Vendored Menagerie Panda assets; full Mink IK + MuJoCo contact validation.",
    ),
    "ur5e_robotiq": RobotSpec(
        id="ur5e_robotiq",
        name="Universal Robots UR5e + Robotiq 2F-85",
        manufacturer="Universal Robots",
        dof=6,
        gripper_type="parallel_jaw_2f85",
        max_gripper_width_m=0.085,
        reach_radius_m=0.850,
        workspace_low=(0.12, -0.40, 0.025),
        workspace_high=(0.82, 0.40, 0.65),
        home_qpos=(0.0, -1.57, 1.57, -1.57, -1.57, 0.0),
        ee_site="pinch",
        supported_skills=("pick", "place", "push", "observe", "status", "finish"),
        status="adapter_ready",
        notes="Drop MuJoCo Menagerie universal_robots_ur5e MJCF via ScenarioSpec / register_robot().",
    ),
    "xarm7": RobotSpec(
        id="xarm7",
        name="UFactory xArm7",
        manufacturer="UFactory",
        dof=7,
        gripper_type="parallel_jaw",
        max_gripper_width_m=0.085,
        reach_radius_m=0.700,
        workspace_low=(0.12, -0.35, 0.025),
        workspace_high=(0.70, 0.35, 0.55),
        home_qpos=(0.0, -0.3, 0.0, 0.8, 0.0, 1.1, 0.0),
        ee_site="link_tcp",
        supported_skills=("pick", "place", "push", "observe", "status", "finish"),
        status="adapter_ready",
        notes="Drop MuJoCo Menagerie ufactory_xarm7 MJCF via register_robot().",
    ),
    "so101_lerobot": RobotSpec(
        id="so101_lerobot",
        name="SO-101 Open-Source Tabletop Arm",
        manufacturer="TheRobotStudio / LeRobot",
        dof=5,
        gripper_type="jaw",
        max_gripper_width_m=0.065,
        reach_radius_m=0.420,
        workspace_low=(0.08, -0.24, 0.015),
        workspace_high=(0.40, 0.24, 0.35),
        home_qpos=(0.0, -0.4, 0.8, 0.6, 0.0),
        ee_site="gripper_frame",
        supported_skills=("pick", "place", "observe", "status", "finish"),
        status="adapter_ready",
        notes="Low-cost LeRobot arm profile; pair with openocto export-dataset --format lerobot.",
    ),
}


def register_robot(spec: RobotSpec, *, overwrite: bool = False) -> None:
    if spec.id in _ROBOTS and not overwrite:
        raise ValueError(f"Robot already registered: {spec.id}")
    _ROBOTS[spec.id] = spec


def get_robot(robot_id: str = "franka_panda") -> RobotSpec:
    if robot_id not in _ROBOTS:
        raise ValueError(f"Unknown robot: {robot_id}; available: {', '.join(sorted(_ROBOTS))}")
    return _ROBOTS[robot_id]


def list_robots() -> list[dict[str, Any]]:
    return [_ROBOTS[k].public_dict() for k in sorted(_ROBOTS)]
