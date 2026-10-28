"""LAB-003 contact dynamics and independent negative predicates; no model API."""
from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from openocto.config import Settings
from openocto.embodiments.mujoco import MujocoEmbodiment
from openocto.scenarios.lab003 import SCENARIO
from openocto.worlds import lab003
from openocto.worlds.lab003 import BLOCK_HALF_SIZE, PAD_CENTERS, PAD_TOP, RelationalSortingWorld
from openocto.worlds.panda import SkillError

pytestmark = pytest.mark.physics


def execute(world, operation, target=None):
    """Privileged targets only in controller/scorer tests, never visual trial evidence."""
    controls = world.plan_skill(operation, target)
    before = world.control_steps
    for control in controls:
        world.step(control)
    assert world.control_steps - before == len(controls)
    return world.skill_result(operation)


def top(world, name):
    result = world.data.xpos[world.model.body(name).id].copy()
    result[2] += BLOCK_HALF_SIZE[2]
    return result


def relocate(world, index, pad=None):
    name = world.object_body_names[index]
    assert execute(world, "pick", top(world, name))["grasp_detected"]
    assert not execute(world, "place", [*PAD_CENTERS[pad or world._assigned_pads[index]], PAD_TOP])["grasp_detected"]


def test_frozen_layouts_are_deterministic_balanced_separated_and_poolable():
    settings = Settings(scenario_id="lab003", mode="engineering")
    with RelationalSortingWorld(seed=3000, render=False) as world:
        body = MujocoEmbodiment(settings, world=world, scenario=SCENARIO)
        expected = SCENARIO.capture_physics_fingerprint(body)
        layouts, near_rows = [], []
        for seed in SCENARIO.benchmark_seeds:
            world.reset(seed)
            state = world.data.qpos.copy()
            positions = world._initial_positions
            layouts.append(tuple(positions.flatten()))
            near = int(np.argmin(world._initial_distances))
            near_rows.append(int(np.sign(positions[near, 1])))
            assert abs(np.diff(world._initial_distances)[0]) >= lab003.INITIAL_DISTANCE_MARGIN
            assert np.all(positions[2, 0] - positions[:2, 0] - 2 * BLOCK_HALF_SIZE[0] >= .04)
            assert not world.evaluate()["success"]
            assert SCENARIO.capture_physics_fingerprint(body) == expected
            world.reset(seed)
            np.testing.assert_array_equal(world.data.qpos, state)
            assert world.control_steps == 0
        assert len(set(layouts)) == 4
        assert near_rows == [-1, 1, -1, 1]
        for name in world.object_body_names:
            assert world.model.jnt_type[world.model.joint(f"{name}_joint").id] == mujoco.mjtJoint.mjJNT_FREE
        assert not np.any(world.model.eq_type == mujoco.mjtEq.mjEQ_WELD)


@pytest.fixture(scope="module")
def completed_world():
    with RelationalSortingWorld(seed=3000, render=False) as world:
        relocate(world, 0)
        # One completed red is insufficient even with stable support.
        execute(world, "finish")
        incomplete = world.evaluate()
        assert incomplete["objects"]["red_a"]["inside_destination"]
        assert not incomplete["success"]
        relocate(world, 1)
        execute(world, "finish")
        assert world.evaluate()["success"]
        yield world


def test_real_contact_sorting_requires_both_assigned_placements(completed_world):
    result = completed_world.evaluate()
    assert result["success"] and result["real_actions"] and result["stable"]
    assert result["protected_reference"]["undisturbed"]
    for item in result["objects"].values():
        assert item["inside_destination"] and item["support_contact"] and item["supported_height"]
        assert item["bilateral_grasp_observed"] and item["released"] and item["relocated"]
    assert 8000 < result["control_steps"] < SCENARIO.control_step_budget


@pytest.mark.parametrize("fault", ["footprint", "support_height", "contact", "release", "grasp", "stability", "safety"])
def test_each_independent_predicate_rejects_fault_injection(completed_world, monkeypatch, fault):
    """Explicit scorer fault injections, not claimed physical trial executions."""
    world = completed_world
    qpos = world.data.qpos.copy()
    history = [value.copy() for value in world._stability]
    try:
        address = world.model.joint("red_a_joint").qposadr[0]
        if fault == "footprint":
            world.data.qpos[address] = PAD_CENTERS[world._assigned_pads[0]][0] + .06
        elif fault == "support_height":
            world.data.qpos[address + 2] += .02
        elif fault == "contact":
            world.data.qpos[address + 2] += .004
        elif fault == "release":
            contacts = world._finger_contacts()
            contacts[world._object_ids[0]] = set(world._finger_bodies)
            monkeypatch.setattr(world, "_finger_contacts", lambda: contacts)
        elif fault == "grasp":
            monkeypatch.setattr(world, "_had_grasp", [False, True])
        elif fault == "stability":
            world._stability[0][0, 0] += .01
        elif fault == "safety":
            monkeypatch.setattr(world, "_constraint_violation", "explicit_test_fault")
        mujoco.mj_forward(world.model, world.data)
        result = world.evaluate()
        assert not result["success"]
        key = {"footprint": "inside_destination", "support_height": "supported_height",
               "contact": "support_contact", "release": "released", "grasp": "bilateral_grasp_observed"}.get(fault)
        if key:
            assert not result["objects"]["red_a"][key]
    finally:
        world.data.qpos[:] = qpos
        mujoco.mj_forward(world.model, world.data)
        world._stability.clear()
        world._stability.extend(history)


def test_swapped_targets_fail_despite_two_real_stable_supported_placements():
    with RelationalSortingWorld(seed=3001, render=False) as world:
        for index in range(2):
            wrong = "yellow" if world._assigned_pads[index] == "blue" else "blue"
            relocate(world, index, wrong)
        execute(world, "finish")
        result = world.evaluate()
        assert result["real_actions"] and result["stable"] and result["constraints_ok"]
        assert result["protected_reference"]["undisturbed"]
        assert all(item["bilateral_grasp_observed"] for item in result["objects"].values())
        assert not any(item["inside_destination"] for item in result["objects"].values())
        assert not result["success"]


def test_physically_returning_green_does_not_erase_protected_disturbance():
    with RelationalSortingWorld(seed=3002, render=False) as world:
        initial = world._initial_positions[2].copy()
        assert execute(world, "pick", top(world, "green"))["grasp_detected"]
        execute(world, "place", [*initial[:2], 0])
        execute(world, "finish")
        result = world.evaluate()
        assert np.linalg.norm(world.data.xpos[world._object_ids[2]] - initial) < .005
        assert result["stable"] and result["constraints_ok"]
        assert result["protected_reference"]["maximum_translation_m"] > .15
        assert result["protected_reference"]["bilateral_grasp_observed"]
        assert not result["protected_reference"]["undisturbed"]
        assert not result["success"]


def test_invalid_action_is_rejected_without_a_physical_step_and_private_state_stays_private():
    with RelationalSortingWorld(seed=3003, render=False) as world:
        with pytest.raises(SkillError, match="safety_envelope"):
            world.step([.9, 0, .2, 1])
        assert world.control_steps == 0
        public = str(world.public_status()) + str(world.skill_result("status"))
        for field in ("red_a", "red_b", "green", "assigned_pad", "initial_red_to_green",
                      "protected_reference", "success", "bilateral_grasp_observed"):
            assert field not in public


@pytest.mark.parametrize("change", ["friction", "dimension", "protected_limit", "helper", "grasp_profile"])
def test_task_physics_and_private_helper_changes_invalidate_fingerprint(monkeypatch, change):
    settings = Settings(scenario_id="lab003", mode="engineering")
    with RelationalSortingWorld(seed=3000, render=False) as world:
        body = MujocoEmbodiment(settings, world=world, scenario=SCENARIO)
        before = SCENARIO.capture_physics_fingerprint(body)
        if change in ("friction", "dimension"):
            field = "friction" if change == "friction" else "size"
            getattr(world.model.geom("red_a_body"), field)[0] *= 1.2
        elif change == "protected_limit":
            monkeypatch.setattr(lab003, "PROTECTED_TRANSLATION_LIMIT", .02)
        elif change == "helper":
            original = world._placement
            monkeypatch.setattr(world, "_placement", lambda index, contacts: original(index, contacts))
        else:
            world.grasp_profile = replace(world.grasp_profile, pick_surface_offset=.02)
        after = SCENARIO.capture_physics_fingerprint(body)
        assert before["configuration"]["scenario"] == after["configuration"]["scenario"]
        assert before["sha256"] != after["sha256"]


def test_reporting_changes_do_not_change_lab003_physics(monkeypatch):
    from openocto.reporting import RunRecorder
    settings = Settings(scenario_id="lab003", mode="engineering")
    with RelationalSortingWorld(seed=3000, render=False) as world:
        body = MujocoEmbodiment(settings, world=world, scenario=SCENARIO)
        before = SCENARIO.capture_physics_fingerprint(body)
        monkeypatch.setattr(RunRecorder, "_report", lambda *_: None)
        assert SCENARIO.capture_physics_fingerprint(body) == before


@pytest.mark.rendering
@pytest.mark.parametrize("seed", SCENARIO.benchmark_seeds)
def test_image_reference_uses_visible_relation_and_real_contact(seed):
    from inspect_robots import Scene
    from openocto.agents.lab003_engineering import RelationalEngineeringPolicy, visible_regions
    settings = Settings(scenario_id="lab003", mode="engineering", seed=seed)
    body = SCENARIO.create_embodiment(settings, checkpoint=lambda: None, on_capture=None)
    try:
        scene = Scene(id=f"lab003-image-reference-{seed}", instruction=SCENARIO.instruction, init_seed=seed)
        observation = body.reset(scene)
        assert len(visible_regions(observation.images["rgb"], "red")) == 2
        assert len(visible_regions(observation.images["rgb"], "green")) == 1
        assert len(visible_regions(observation.images["rgb"], "blue")) == 1
        assert len(visible_regions(observation.images["rgb"], "yellow")) == 1
        policy = RelationalEngineeringPolicy(body.current_frame, body.plan)
        policy.bind(body.info)
        policy.reset(scene)
        for _ in range(5):
            chunk = policy.act(observation)
            terminated = False
            for action in chunk.actions:
                result = body.step(action)
                observation = result.observation
                if result.terminated:
                    terminated = True
                    break
            if terminated:
                break
        assert body.latest_evaluation["success"]
        assert body.steps < SCENARIO.control_step_budget
        assert policy.attempts == 4
        assert policy.calls == 0
        assert all(note["target"] is None or set(note["target"]) == {"bbox", "point"} for note in policy.notes)
    finally:
        body.close()
