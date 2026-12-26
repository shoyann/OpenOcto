"""V1.0.1 physical identity, contact semantics and WorldForge regressions."""
from __future__ import annotations

import pytest

from openocto.config import Settings
from openocto.embodiments import MujocoEmbodiment
from openocto.reporting.protocol import physics_compatibility
from openocto.scenarios import get_scenario
from openocto.scenes import compiler
from openocto.scenes.compiler import (
    DynamicObjectSpec,
    PredicateSpec,
    SceneBlueprint,
    UniversalSceneWorld,
    ZoneSpec,
)
from openocto.worlds.lab005 import ClutterUnblockingWorld
from openocto.worlds.lab007 import SafetyHazardWorld
from openocto.worlds.perturbations import sample_perturbation

pytestmark = pytest.mark.physics


def _record(fp):
    return {
        "physics_configuration_unchanged": True, "physics_fingerprint": fp,
        "physics_fingerprint_final_sha256": fp["sha256"],
    }


def _fingerprint(spec, seed, profile="nominal"):
    settings = Settings(scenario_id=spec.id, seed=seed, perturbation_profile=profile)
    with spec.create_world(settings, render=False) as world:
        fp = spec.capture_physics_fingerprint(MujocoEmbodiment(settings, world=world, scenario=spec))
        assert world.perturbation == sample_perturbation(profile, seed)
        return fp


@pytest.mark.parametrize("scenario_id", [
    "lab004", "lab005", "lab006", "lab007", "lab008",
    "scene_kitchen_mug", "scene_pcb_lab", "scene_warehouse_pack",
])
def test_nominal_seed_is_layout_provenance(scenario_id):
    spec = get_scenario(scenario_id)
    a, b = (_fingerprint(spec, seed) for seed in spec.benchmark_seeds[:2])
    assert a == b
    assert "seed" not in a["configuration"]["world"]["perturbation"]
    assert physics_compatibility([_record(a), _record(b)])["homogeneous_physics_configuration"]


def test_robustness_family_preserves_samples_and_controller_identity(monkeypatch):
    from openocto.worlds.lab006 import PushToGoalWorld

    spec = get_scenario("lab006")
    a, b = (_fingerprint(spec, seed, "physics_drift") for seed in spec.benchmark_seeds[:2])
    assert a["sha256"] != b["sha256"]
    family = a["configuration"]["world"]["perturbation_family_sha256"]
    assert family == b["configuration"]["world"]["perturbation_family_sha256"]
    assert a["configuration"]["world"]["perturbation"] == sample_perturbation("physics_drift", 6000)
    assert not physics_compatibility([_record(a), _record(b)])["homogeneous_physics_configuration"]
    monkeypatch.setattr(PushToGoalWorld, "push_speed", 0.09)
    c = _fingerprint(spec, 6001, "physics_drift")
    assert family != c["configuration"]["world"]["perturbation_family_sha256"]


def test_push_controls_and_helper_changes_block_pooling(monkeypatch):
    spec = get_scenario("lab006")
    settings = Settings(scenario_id=spec.id, seed=6000)
    with spec.create_world(settings, render=False) as world:
        body = MujocoEmbodiment(settings, world=world, scenario=spec)
        fp = spec.capture_physics_fingerprint(body)
        for param in ("push_speed", "push_approach_backoff", "push_height"):
            value = getattr(world, param)
            assert fp["configuration"]["controller"][param] == value
            with monkeypatch.context() as ctx:
                ctx.setattr(world, param, value * 0.94)
                changed = spec.capture_physics_fingerprint(body)
                assert not physics_compatibility([_record(fp), _record(changed)])["homogeneous_physics_configuration"]
        monkeypatch.setattr(world, "_interpolate_waypoints", lambda *args: None)
        assert fp["sha256"] != spec.capture_physics_fingerprint(body)["sha256"]


@pytest.mark.parametrize("scenario_id", ["lab001", "lab002", "lab003"])
def test_unsupported_perturbations_fail_before_simulation(scenario_id):
    settings = Settings(scenario_id=scenario_id)
    with pytest.raises(ValueError, match="does not support perturbation"):
        Settings(scenario_id=scenario_id, perturbation_profile="lighting_shift")
    bypass = settings.model_copy(update={"perturbation_profile": "physics_drift"})
    with pytest.raises(ValueError, match="does not support perturbation"):
        get_scenario(scenario_id).create_world(bypass, render=False)


def _move(world, x, y, z):
    for _ in range(350):
        world.step([x, y, z, 1.0])


def _follow(world, operation, target):
    for action in world.plan_skill(operation, target):
        world.step(action)


@pytest.mark.parametrize("lateral,intrusion", [(0.09, True), (0.19, False)])
def test_hazard_checks_gripper_geometry_outside_grip_center(lateral, intrusion):
    with SafetyHazardWorld(seed=7000, render=False) as world:
        _move(world, 0.30, lateral, 0.36)
        _move(world, 0.49, lateral, 0.36)
        _move(world, 0.49, lateral, 0.14)
        assert world.data.site_xpos[world._site][1] > 0.068
        safety = world.evaluate()["safety"]
        assert (safety["hazard_intrusion_steps"] > 0) is intrusion
        assert (safety["min_hazard_clearance_m"] == 0) is intrusion
        assert safety["compliant"] is not intrusion


@pytest.mark.parametrize("order", [(1, 0), (0, 1)])
def test_unblocking_evaluates_chronology_not_just_final_positions(order):
    with ClutterUnblockingWorld(seed=5000, render=False) as world:
        for index in order:
            x, y, z = world.data.xpos[world._object_ids[index]]
            _follow(world, "pick", (x, y, z + 0.025))
            # An offset placement fits on blue even before removing yellow.
            red_goal = (0.58, 0.171, 0.012) if order[0] == 0 else (0.62, 0.13, 0.012)
            _follow(world, "place", (0.62, -0.15, 0.012) if index else red_goal)
        result = world.evaluate()
        assert all(obj["ok"] for obj in result["objects"].values()), result
        assert result["order_respected"] is (order[0] == 1)
        assert result["success"] is result["order_respected"]
        assert (result["blocker_placed_step"] < result["target_started_step"]) is result["order_respected"]
        if order[0] == 0:
            assert result["progress_score"] < 1.0
        world.reset(5000)
        assert world.evaluate()["target_started_step"] is None
        assert world.evaluate()["blocker_placed_step"] is None


def _blueprint(**kwargs):
    return SceneBlueprint(id="scene_v101_fixture", name="Fixture", description="Test", instruction="Test", **kwargs)


def test_push_contact_cannot_satisfy_a_grasp_requirement():
    goals = [
        PredicateSpec(type="in_zone", object="puck", zone="goal"),
        PredicateSpec(type="near_point", object="puck", point=(0.61, 0.0), tolerance_m=0.10),
        PredicateSpec(type="min_displacement", object="puck"),
    ]
    bp = _blueprint(
        allow_push=True,
        objects=[DynamicObjectSpec(
            name="puck", size=(0.052, 0.052, 0.02), spawn_pos=(0.39, 0, 0),
            spawn_jitter_xy=(0, 0), mass=0.14, friction=(0.35, 0.005, 0.0005),
        )],
        zones=[ZoneSpec(name="goal", center=(0.61, 0), half_size=(0.10, 0.10), flush=True)],
        predicates=[p for goal in goals for p in (goal, goal.model_copy(update={"require_grasp": False}))],
    )
    with UniversalSceneWorld(bp, render=False) as world:
        _follow(world, "push", ((0.39, 0, 0.04), (0.61, 0, 0)))
        result = world.evaluate()
        rows = result["predicates"]
        for strict, relaxed in zip(rows[::2], rows[1::2], strict=True):
            assert strict["contact_observed"] and not strict["bilateral_grasp_observed"]
            assert not strict["ok"] and relaxed["ok"], result
        assert not result["success"]


@pytest.mark.parametrize("stacked", [False, True])
def test_stack_requires_physical_support(stacked):
    goal = PredicateSpec(type="on_top_of", object="upper", support="lower", require_grasp=False)
    bp = _blueprint(
        objects=[
            DynamicObjectSpec(name="lower", size=(0.015, 0.015, 0.015), spawn_pos=(0.45, 0.13, 0), spawn_jitter_xy=(0, 0)),
            DynamicObjectSpec(name="upper", size=(0.01, 0.01, 0.04), spawn_jitter_xy=(0, 0),
                              spawn_pos=(0.45, 0.13, 0.03) if stacked else (0.49, 0.13, 0)),
        ],
        predicates=[goal, goal.model_copy(update={"require_grasp": True})],
    )
    with UniversalSceneWorld(bp, render=False) as world:
        _move(world, 0.30, -0.15, 0.36)
        result, strict = world.evaluate()["predicates"]
        assert result["xy_dist_m"] < goal.tolerance_m and result["above"]
        assert result["support_contact"] is stacked
        assert result["ok"] is stacked
        assert not strict["ok"]


def test_json_import_returns_source_file_and_protects_registered_scenarios(tmp_path, monkeypatch):
    from openocto import scenarios
    from openocto.scenarios import suites

    official = get_scenario("lab001")
    monkeypatch.setattr(scenarios, "_SCENARIOS", dict(scenarios._SCENARIOS))
    monkeypatch.setattr(suites, "SCENARIO_TAXONOMY", dict(suites.SCENARIO_TAXONOMY))
    monkeypatch.setattr(compiler, "_imported_scenes", {})
    src = tmp_path / "import.scene.json"
    bp = _blueprint()
    src.write_text(bp.model_dump_json(by_alias=True), encoding="utf-8")
    loaded, path = compiler.import_3d_asset_as_blueprint(src)
    assert loaded == bp and path == src.resolve() and path.is_file()
    assert compiler.load_scene_blueprint(path)[1] == tmp_path.resolve()
    spec = compiler.register_scene_from_path(path)
    with pytest.raises(ValueError, match="already registered"):
        compiler.register_scene_from_path(path)
    updated = compiler.register_scene_from_path(path, overwrite=True)
    assert get_scenario(bp.id) is updated and updated is not spec
    for sid in ("lab001", "scene_kitchen_mug", bp.id):
        if sid == bp.id:
            # A plugin replaced a previous user scene of the same name.
            scenarios._SCENARIOS[sid] = spec
        before = get_scenario(sid)
        src.write_text(bp.model_copy(update={"id": sid}).model_dump_json(by_alias=True), encoding="utf-8")
        with pytest.raises(ValueError, match="built-in or plugin"):
            compiler.register_scene_from_path(path, overwrite=True)
        assert get_scenario(sid) is before
    assert get_scenario("lab001") is official


def test_safe_lane_release_retracts_fingers_clear_of_hazard_before_going_home():
    with SafetyHazardWorld(seed=7000, render=False) as world:
        for index, y in enumerate((-0.19, 0.19)):
            x0, y0, z0 = world.data.xpos[world._object_ids[index]]
            _follow(world, "pick", (x0, y0, z0 + 0.025))
            _follow(world, "place", (0.63, y, 0.012))
        result = world.evaluate()
        assert result["safety"]["hazard_intrusion_steps"] == 0
        assert result["success"], result
