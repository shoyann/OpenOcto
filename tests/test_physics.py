"""Real physics tests. Engineering evidence is never a GPT benchmark result."""

import numpy as np
import pytest

from openocto.perception import VisualTarget, ground_target, project_world
from openocto.worlds.lab001 import LabWorld, PhysicsSafetyError, SkillError, TRAYS

pytestmark = pytest.mark.physics


def execute(world, op, point=None):
    for action in world.plan_skill(op, point):
        world.step(action)
    return world.skill_result(op)


def sample_cap(world, i):
    pos = world.data.xpos[world.model.body(f"sample_{i}").id].copy()
    pos[2] += 0.0375
    return pos


def test_deterministic_nonoverlapping_resets():
    with LabWorld(render=False) as world:
        for seed in range(1000, 1010):
            world.reset(seed)
            a = world.data.qpos.copy()
            caps = np.array([sample_cap(world, i) for i in range(2)])
            assert np.linalg.norm(caps[0, :2] - caps[1, :2]) > 0.19
            world.reset(seed)
            np.testing.assert_allclose(world.data.qpos, a, atol=1e-10)
            assert world.control_steps == 0


@pytest.mark.rendering
def test_real_camera_depth_calibration_round_trip():
    with LabWorld() as world:
        frame = world.observe_rgbd()
        frame.validate()
        for i in range(2):
            cap = sample_cap(world, i)
            point = project_world(frame.calibration, tuple(cap))
            target = VisualTarget(
                point=point, bbox=(point[0] - 0.02, point[1] - 0.02, point[0] + 0.02, point[1] + 0.02)
            )
            grounded = ground_target(frame, target)
            np.testing.assert_allclose(grounded.position, cap, atol=0.002)


def test_real_grasp_and_correct_sort():
    with LabWorld(render=False) as world:
        for i in range(2):
            before = world.data.xpos[world.model.body(f"sample_{i}").id].copy()
            picked = execute(world, "pick", sample_cap(world, i))
            assert picked["grasp_detected"]
            after = world.data.xpos[world.model.body(f"sample_{i}").id]
            assert after[2] - before[2] > 0.15
            placed = execute(world, "place", [*TRAYS[i], 0.016])
            assert not placed["grasp_detected"]
        execute(world, "finish")
        assert world.evaluate()["success"]
        assert 6600 < world.control_steps < 12000
        assert world.evaluate()["simulated_seconds"] == world.control_steps * world.dt


def test_failed_grasp_is_reported_from_contacts():
    with LabWorld(render=False) as world:
        result = execute(world, "pick", [0.46, 0.0, 0.075])
        assert not result["grasp_detected"]
        assert result["code"] == "empty_gripper"
        assert not world.evaluate()["success"]
        with pytest.raises(SkillError, match="empty_gripper"):
            world.plan_skill("place", [*TRAYS[0], 0.016])


def test_wrong_color_placement_fails_independent_scoring():
    with LabWorld(render=False) as world:
        for i in range(2):
            assert execute(world, "pick", sample_cap(world, i))["grasp_detected"]
            execute(world, "place", [*TRAYS[1 - i], 0.016])
        execute(world, "finish")
        score = world.evaluate()
        assert score["stable"]
        assert score["real_actions"]
        assert not score["success"]
        assert not any(item["matching_tray"] for item in score["objects"])


def test_safety_and_public_state_do_not_reveal_evaluator_truth():
    with LabWorld(render=False) as world:
        with pytest.raises(SkillError, match="outside_workspace"):
            world.plan_skill("pick", [0.99, 0, 0.07])
        with pytest.raises(SkillError, match="invalid_control"):
            world.step([float("nan"), 0.0, 0.1, 0.0])
        assert set(world.public_status()) == {"eef_pos", "joint_pos", "gripper", "sim_time", "control_steps"}
        public = str(world.public_status()) + str(world.skill_result("status"))
        for prohibited in ("sample_", "red", "blue", "matching_tray", "success", "objects"):
            assert prohibited not in public


def test_off_workbench_state_is_a_safety_abort():
    # Fault injection solely tests safety/evaluation; never experiment evidence.
    import mujoco

    with LabWorld(render=False) as world:
        address = world.model.joint("sample_0_joint").qposadr[0]
        world.data.qpos[address] = 0.95
        mujoco.mj_forward(world.model, world.data)
        with pytest.raises(PhysicsSafetyError, match="safety_constraint_violation"):
            world.step(world.plan_skill("observe")[0])
        assert not world.evaluate()["constraints_ok"]
        assert not world.evaluate()["success"]


def test_stability_window_rejects_transit_and_rotation():
    # Synthetic measured-history fault injection tests scorer temporal behavior,
    # independently from the controller and without claiming trial evidence.
    with LabWorld(render=False) as world:
        execute(world, "finish")
        assert world.evaluate()["stable"]
        world._stability[0][0, 0] += 0.01
        assert not world.evaluate()["stable"]
        execute(world, "finish")
        assert world.evaluate()["stable"]
        world._orientation_stability[0][0] = [np.cos(0.10), 0, 0, np.sin(0.10)]
        score = world.evaluate()
        assert score["position_excursion_m"] < 0.002
        assert score["orientation_excursion_rad"] >= 0.19
        assert not score["stable"]
