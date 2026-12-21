"""Versioned, deterministic domain perturbation profiles for robustness benchmarking.

Every sampled perturbation is seeded deterministically and recorded into the
scenario physics fingerprint so perturbed runs are 100% reproducible and never
silently pooled with nominal runs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

PERTURBATION_SCHEMA = "openocto-perturbation-v1"


@dataclass(frozen=True)
class PerturbationSpec:
    name: str
    description: str
    lighting_scale_range: tuple[float, float] = (1.0, 1.0)
    ambient_delta_range: tuple[float, float] = (0.0, 0.0)
    friction_scale_range: tuple[float, float] = (1.0, 1.0)
    mass_scale_range: tuple[float, float] = (1.0, 1.0)
    camera_pos_jitter_m: float = 0.0


PERTURBATION_PROFILES: dict[str, PerturbationSpec] = {
    "nominal": PerturbationSpec(
        name="nominal",
        description="Official unperturbed physical and visual baseline.",
    ),
    "lighting_shift": PerturbationSpec(
        name="lighting_shift",
        description="Randomized directional/ambient lighting intensity to test visual perception robustness.",
        lighting_scale_range=(0.60, 1.40),
        ambient_delta_range=(-0.10, 0.14),
    ),
    "physics_drift": PerturbationSpec(
        name="physics_drift",
        description="Randomized object friction (+/-30%) and mass (+/-25%) to test manipulation robustness.",
        friction_scale_range=(0.72, 1.32),
        mass_scale_range=(0.78, 1.25),
    ),
    "camera_jitter": PerturbationSpec(
        name="camera_jitter",
        description="Small overhead camera position shift (+/-15 mm XY, +/-25 mm Z) with consistent calibration.",
        camera_pos_jitter_m=0.015,
    ),
    "stress_test": PerturbationSpec(
        name="stress_test",
        description="Combined lighting, contact physics drift, and camera jitter stress profile.",
        lighting_scale_range=(0.65, 1.35),
        ambient_delta_range=(-0.08, 0.12),
        friction_scale_range=(0.75, 1.28),
        mass_scale_range=(0.80, 1.22),
        camera_pos_jitter_m=0.012,
    ),
}


def get_perturbation_spec(name: str) -> PerturbationSpec:
    if name not in PERTURBATION_PROFILES:
        raise ValueError(f"Unknown perturbation profile: {name}; available: {', '.join(sorted(PERTURBATION_PROFILES))}")
    return PERTURBATION_PROFILES[name]


def list_perturbation_profiles() -> list[dict[str, Any]]:
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "lighting_scale_range": list(spec.lighting_scale_range),
            "friction_scale_range": list(spec.friction_scale_range),
            "mass_scale_range": list(spec.mass_scale_range),
            "camera_pos_jitter_m": spec.camera_pos_jitter_m,
        }
        for spec in PERTURBATION_PROFILES.values()
    ]


def sample_perturbation(profile_name: str, seed: int) -> dict[str, Any]:
    """Deterministically sample concrete physical/visual perturbation parameters."""
    spec = get_perturbation_spec(profile_name)
    if profile_name == "nominal":
        return {
            "schema": PERTURBATION_SCHEMA,
            "profile": "nominal",
            "seed": int(seed),
            "lighting_scale": 1.0,
            "ambient_delta": 0.0,
            "friction_scale": 1.0,
            "mass_scale": 1.0,
            "camera_offset_m": [0.0, 0.0, 0.0],
        }
    rng = np.random.default_rng((int(seed) ^ 0x5F3759DF) & 0xFFFFFFFF)
    lighting_scale = float(rng.uniform(*spec.lighting_scale_range))
    ambient_delta = float(rng.uniform(*spec.ambient_delta_range))
    friction_scale = float(rng.uniform(*spec.friction_scale_range))
    mass_scale = float(rng.uniform(*spec.mass_scale_range))
    j = spec.camera_pos_jitter_m
    camera_offset = (
        [float(rng.uniform(-j, j)), float(rng.uniform(-j, j)), float(rng.uniform(-1.5 * j, 1.5 * j))]
        if j > 0
        else [0.0, 0.0, 0.0]
    )
    return {
        "schema": PERTURBATION_SCHEMA,
        "profile": spec.name,
        "seed": int(seed),
        "lighting_scale": round(lighting_scale, 5),
        "ambient_delta": round(ambient_delta, 5),
        "friction_scale": round(friction_scale, 5),
        "mass_scale": round(mass_scale, 5),
        "camera_offset_m": [round(v, 5) for v in camera_offset],
    }


def look_at_quat(pos: tuple[float, float, float], target: tuple[float, float, float]) -> str:
    """Compute a MuJoCo camera quaternion (w x y z) looking from pos toward target (Z-up world)."""
    p = np.asarray(pos, dtype=float)
    t = np.asarray(target, dtype=float)
    forward = t - p
    forward = forward / np.linalg.norm(forward)
    # MuJoCo camera looks down -Z, with +X right and +Y up.
    cam_z = -forward
    world_up = np.array([0.0, 0.0, 1.0])
    cam_x = np.cross(world_up, cam_z)
    if np.linalg.norm(cam_x) < 1e-6:
        cam_x = np.array([1.0, 0.0, 0.0])
    else:
        cam_x = cam_x / np.linalg.norm(cam_x)
    cam_y = np.cross(cam_z, cam_x)
    R = np.column_stack((cam_x, cam_y, cam_z))
    trace = float(np.trace(R))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return f"{w:.6f} {x:.6f} {y:.6f} {z:.6f}"
