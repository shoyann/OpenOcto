"""Real rectangular-object dynamics; scripted tests are not model evaluations."""
import mujoco
import numpy as np
import pytest

from openocto.perception import VisualTarget, ground_target, project_world
from openocto.worlds.lab002 import BLOCK_HALF_SIZE, DESTINATION, DESTINATION_TOP, RelocationWorld
from openocto.worlds.panda import PhysicsSafetyError, SkillError

pytestmark = pytest.mark.physics


def execute(world, operation, target=None):
    actions = world.plan_skill(operation, target)
    before = world.control_steps
    for action in actions:
        world.step(action)
    assert world.control_steps - before == len(actions)
    return world.skill_result(operation)


def block_top(world):
    # Privileged target selection is permitted only in this controller unit test.
    # Published scenario runs use RGB-D engineering policy selections instead.
    position = world.data.xpos[world.model.body("block").id].copy()
    position[2] += BLOCK_HALF_SIZE[2]
    return position


def test_rectangular_free_body_and_deterministic_separate_layouts():
    with RelocationWorld(render=False) as world:
        assert world.model.geom_type[world.model.geom("block_body").id] == mujoco.mjtGeom.mjGEOM_BOX
        assert world.model.jnt_type[world.model.joint("block_joint").id] == mujoco.mjtJoint.mjJNT_FREE
        assert not np.any(world.model.eq_type == mujoco.mjtEq.mjEQ_WELD)
        layouts = []
        for seed in (2000, 2001, 2002):
            world.reset(seed)
            initial = world.data.qpos.copy()
            layouts.append(block_top(world))
            assert not world.evaluate()["success"]
            assert not world.evaluate()["real_actions"]
            world.reset(seed)
            np.testing.assert_array_equal(world.data.qpos, initial)
            assert world.control_steps == 0
        assert len({tuple(position) for position in layouts}) == 3


@pytest.mark.parametrize("seed", [2000, 2001, 2002])
def test_bilateral_contact_lift_and_supported_relocation(seed):
    with RelocationWorld(seed=seed, render=False) as world:
        before = world.data.xpos[world.model.body("block").id].copy()
        grasp = execute(world, "pick", block_top(world))
        assert grasp["grasp_detected"]
        assert world.data.xpos[world.model.body("block").id, 2] - before[2] > 0.15
        assert not world.evaluate()["success"]
        release = execute(world, "place", [*DESTINATION, DESTINATION_TOP])
        assert not release["grasp_detected"]
        execute(world, "finish")
        result = world.evaluate()
        assert result["success"]
        assert result["scoring_version"] == "lab002-stability-v1"
        assert result["object"]["bilateral_grasp_observed"]
        assert result["object"]["support_contact"]
        assert result["object"]["inside_destination"]
        assert result["object"]["released"]
        assert result["stable"] and result["constraints_ok"] and result["real_actions"]
        assert result["simulated_seconds"] == world.control_steps * world.dt
        assert world.initialization_steps == 100
        assert 4000 < world.control_steps < 7000


def test_genuine_manipulation_to_wrong_region_is_a_task_failure():
    with RelocationWorld(render=False) as world:
        assert execute(world, "pick", block_top(world))["grasp_detected"]
        execute(world, "place", [0.60, -0.12, 0.0])
        execute(world, "finish")
        result = world.evaluate()
        assert result["real_actions"] and result["stable"]
        assert not result["object"]["inside_destination"]
        assert not result["object"]["support_contact"]
        assert not result["success"]


def test_failed_grasp_and_public_information_boundary():
    with RelocationWorld(render=False) as world:
        failed = execute(world, "pick", [0.47, 0, 0.05])
        assert not failed["grasp_detected"]
        assert not world.evaluate()["real_actions"]
        assert not world.evaluate()["success"]
        with pytest.raises(SkillError, match="empty_gripper"):
            world.plan_skill("place", [*DESTINATION, DESTINATION_TOP])
        assert set(world.public_status()) == {"eef_pos", "joint_pos", "gripper", "sim_time", "control_steps"}
        public = str(world.public_status()) + str(world.skill_result("status"))
        for field in ("inside_destination", "support_contact", "bilateral_grasp_observed", "block", "success"):
            assert field not in public


def test_safety_and_stability_remain_independent_of_claimed_completion():
    with RelocationWorld(render=False) as world:
        execute(world, "finish")
        assert world.evaluate()["stable"]
        assert not world.evaluate()["success"]
        world._stability[0][0, 0] += 0.01  # Synthetic scorer history fault, not a trial.
        assert not world.evaluate()["stable"]
        address = world.model.joint("block_joint").qposadr[0]
        world.data.qpos[address] = 0.95  # Explicit safety fault injection only.
        mujoco.mj_forward(world.model, world.data)
        with pytest.raises(PhysicsSafetyError):
            world.step(world.plan_skill("observe")[0])
        assert world.control_steps == round(2 / world.dt) + 1
        assert not world.evaluate()["constraints_ok"]
        assert not world.evaluate()["success"]


@pytest.mark.rendering
def test_block_rgbd_surface_grounding_round_trip():
    with RelocationWorld(seed=2000) as world:
        frame = world.observe_rgbd()
        actual = block_top(world)
        point = project_world(frame.calibration, tuple(actual))
        target = VisualTarget(point=point, bbox=(point[0] - .015, point[1] - .015, point[0] + .015, point[1] + .015))
        np.testing.assert_allclose(ground_target(frame, target).position, actual, atol=.002)
