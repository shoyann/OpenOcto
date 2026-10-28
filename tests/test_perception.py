import numpy as np
import pytest
from pydantic import ValidationError

from openocto.perception import CameraCalibration, GroundingError, RGBDFrame, VisualTarget, ground_target, project_world


def make_frame():
    transform = np.eye(4)
    transform[:3, 3] = [0.1, -0.2, 0.5]
    return RGBDFrame(np.zeros((101, 101, 3), dtype=np.uint8), np.ones((101, 101), dtype=np.float32), CameraCalibration(101, 101, 100, 100, 50, 50, transform))


def test_camera_round_trip_and_depth():
    frame = make_frame()
    target = VisualTarget(bbox=(0.5, 0.3, 0.7, 0.5), point=(0.6, 0.4))
    grounded = ground_target(frame, target)
    np.testing.assert_allclose(grounded.position, [0.2, -0.3, 1.5])
    np.testing.assert_allclose(project_world(frame.calibration, grounded.position), target.point)


@pytest.mark.parametrize("value", [np.nan, np.inf, -1, 0, 100])
def test_invalid_depth(value):
    frame = make_frame()
    frame.depth[:] = value
    with pytest.raises(GroundingError, match="Depth"):
        ground_target(frame, VisualTarget(bbox=(0, 0, 1, 1), point=(0.5, 0.5)))


def test_depth_edge_rejected():
    frame = make_frame()
    frame.depth[50:, :] = 1.2
    with pytest.raises(GroundingError, match="edge"):
        ground_target(frame, VisualTarget(bbox=(0, 0, 1, 1), point=(0.5, 0.5)))


@pytest.mark.parametrize("bbox,point", [((0, 0, 1, 1), (np.nan, .5)), ((0, 0, 1, 1), (1.1, .5)), ((.7, 0, .4, 1), (.5, .5)), ((0, 0, .4, .4), (.5, .5))])
def test_invalid_selections(bbox, point):
    with pytest.raises(ValidationError):
        VisualTarget(bbox=bbox, point=point)


def test_workspace_and_invalid_calibration():
    frame = make_frame()
    target = VisualTarget(bbox=(0, 0, 1, 1), point=(.5, .5))
    with pytest.raises(GroundingError, match="workspace"):
        ground_target(frame, target, workspace_max=(1, 1, 1))
    frame.calibration.world_from_camera[0, 0] = 2
    with pytest.raises(GroundingError, match="orthonormal"):
        ground_target(frame, target)


def test_pixel_boundary_is_supported():
    result = ground_target(make_frame(), VisualTarget(bbox=(0, 0, 1, 1), point=(1, 1)))
    assert result.pixel == (100, 100)
