from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, model_validator


class GroundingError(ValueError):
    """An actionable, public error; never includes privileged scene state."""


class VisualTarget(BaseModel):
    """Normalized [0,1] pixel-centre coordinates, origin at image top left."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    bbox: tuple[float, float, float, float]
    point: tuple[float, float]

    @model_validator(mode="after")
    def valid_coordinates(self) -> VisualTarget:
        values = (*self.bbox, *self.point)
        if not all(np.isfinite(v) and 0 <= v <= 1 for v in values):
            raise ValueError("Coordinates must be finite and normalized to [0,1]")
        x0, y0, x1, y1 = self.bbox
        u, v = self.point
        if x0 >= x1 or y0 >= y1:
            raise ValueError("bbox must have positive width and height")
        if not (x0 <= u <= x1 and y0 <= v <= y1):
            raise ValueError("Selected point must lie inside bbox")
        return self


@dataclass(frozen=True)
class CameraCalibration:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    world_from_camera: NDArray[np.float64]

    def validate(self) -> None:
        if self.width < 2 or self.height < 2:
            raise GroundingError("Camera image dimensions are invalid")
        if not all(np.isfinite(x) for x in (self.fx, self.fy, self.cx, self.cy)) or min(self.fx, self.fy) <= 0:
            raise GroundingError("Camera intrinsics are invalid")
        transform = np.asarray(self.world_from_camera)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise GroundingError("Camera extrinsics are invalid")
        if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6):
            raise GroundingError("Camera transform is not homogeneous")
        r = transform[:3, :3]
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1, atol=1e-5):
            raise GroundingError("Camera rotation is not orthonormal")


@dataclass(frozen=True)
class RGBDFrame:
    rgb: NDArray[np.uint8]
    depth: NDArray[np.float32]
    calibration: CameraCalibration

    def validate(self) -> None:
        self.calibration.validate()
        h, w = self.calibration.height, self.calibration.width
        if self.rgb.shape != (h, w, 3) or self.rgb.dtype != np.uint8:
            raise GroundingError("RGB frame shape or type is invalid")
        if self.depth.shape != (h, w) or not np.issubdtype(self.depth.dtype, np.floating):
            raise GroundingError("Depth frame shape or type is invalid")


@dataclass(frozen=True)
class GroundedTarget:
    position: tuple[float, float, float]
    confidence: float
    depth: float
    pixel: tuple[int, int]


def ground_target(
    frame: RGBDFrame,
    target: VisualTarget,
    *,
    workspace_min: tuple[float, float, float] | None = None,
    workspace_max: tuple[float, float, float] | None = None,
    max_depth_spread: float = 0.035,
) -> GroundedTarget:
    """Backproject measured depth using a 5x5 patch limited to the model's bbox.

    Depth is camera optical-axis distance in metres, not Euclidean ray length.
    Patch must have >=60% valid samples; discontinuities are rejected. Bounds are
    a conservative robot workspace, never an object-pose lookup.
    """
    frame.validate()
    cal = frame.calibration
    u, v = target.point[0] * (cal.width - 1), target.point[1] * (cal.height - 1)
    ix, iy = int(round(u)), int(round(v))
    x0, y0, x1, y1 = target.bbox
    left = max(0, ix - 2, int(np.ceil(x0 * (cal.width - 1))))
    right = min(cal.width, ix + 3, int(np.floor(x1 * (cal.width - 1))) + 1)
    top = max(0, iy - 2, int(np.ceil(y0 * (cal.height - 1))))
    bottom = min(cal.height, iy + 3, int(np.floor(y1 * (cal.height - 1))) + 1)
    patch = frame.depth[top:bottom, left:right]
    if patch.size == 0:
        raise GroundingError("Selection is smaller than a depth pixel; select a larger visible region")
    valid = np.isfinite(patch) & (patch > 0.05) & (patch < 5.0)
    ratio = float(valid.mean())
    if ratio < 0.6 or not (np.isfinite(frame.depth[iy, ix]) and 0.05 < frame.depth[iy, ix] < 5):
        raise GroundingError("Depth is missing at selected point; observe and select a visible surface")
    samples = patch[valid]
    if float(np.ptp(samples)) > max_depth_spread:
        raise GroundingError("Depth edge or occlusion at selection; select the interior of the target")
    depth = float(np.median(samples))
    camera_xyz = np.array([(u - cal.cx) * depth / cal.fx, (v - cal.cy) * depth / cal.fy, depth, 1])
    world_xyz = (cal.world_from_camera @ camera_xyz)[:3]
    if workspace_min is not None and np.any(world_xyz < workspace_min):
        raise GroundingError("Selected point is outside the safe robot workspace")
    if workspace_max is not None and np.any(world_xyz > workspace_max):
        raise GroundingError("Selected point is outside the safe robot workspace")
    confidence = ratio * max(0.0, 1 - float(np.std(samples)) / max_depth_spread)
    return GroundedTarget(tuple(float(x) for x in world_xyz), confidence, depth, (ix, iy))


def project_world(calibration: CameraCalibration, point: tuple[float, float, float]) -> tuple[float, float]:
    """Calibration utility; production policy never receives object positions."""
    calibration.validate()
    camera = np.linalg.inv(calibration.world_from_camera) @ np.array([*point, 1])
    if camera[2] <= 0:
        raise GroundingError("Point is behind the camera")
    u = calibration.fx * camera[0] / camera[2] + calibration.cx
    v = calibration.fy * camera[1] / camera[2] + calibration.cy
    return float(u / (calibration.width - 1)), float(v / (calibration.height - 1))
