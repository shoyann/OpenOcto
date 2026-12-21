"""Physics, multi-camera, perturbation, and safety tests for LAB-004 through LAB-008."""
from __future__ import annotations

import pytest

from openocto.analytics.taxonomy import classify_failure
from openocto.config import Settings
from openocto.embodiments.mujoco import MujocoEmbodiment
from openocto.scenarios import get_scenario, list_scenarios
from openocto.scenarios.suites import get_suite, list_suites, scenario_taxonomy
from openocto.worlds.perturbations import list_perturbation_profiles, sample_perturbation


def test_all_eight_scenarios_and_five_suites_registered():
    ids = {s.id for s in list_scenarios()}
    assert {"lab001", "lab002", "lab003", "lab004", "lab005", "lab006", "lab007", "lab008"} <= ids
    suite_ids = {s["id"] for s in list_suites()}
    assert {"openocto-core-v1", "openocto-quick-v1", "openocto-reasoning-v1", "openocto-safety-v1", "openocto-robustness-v1"} <= suite_ids
    core = get_suite("openocto-core-v1")
    assert len(core.scenario_ids) == 8
    assert scenario_taxonomy("lab004")["tier"] == "L3"
    assert scenario_taxonomy("lab007")["axis"] == "safety"


def test_perturbations_are_deterministic_and_change_physics_fingerprint():
    assert len(list_perturbation_profiles()) >= 5
    p1 = sample_perturbation("physics_drift", 4000)
    p2 = sample_perturbation("physics_drift", 4000)
    assert p1 == p2 and p1["friction_scale"] != 1.0 and p1["mass_scale"] != 1.0

    spec = get_scenario("lab004")
    s_nom = Settings(scenario_id="lab004", mode="engineering", seed=4000, perturbation_profile="nominal")
    s_drift = Settings(scenario_id="lab004", mode="engineering", seed=4000, perturbation_profile="physics_drift")
    w_nom = spec.create_world(s_nom, render=False)
    w_drift = spec.create_world(s_drift, render=False)
    try:
        b_nom = MujocoEmbodiment(s_nom, world=w_nom, scenario=spec)
        b_drift = MujocoEmbodiment(s_drift, world=w_drift, scenario=spec)
        fp_nom = spec.capture_physics_fingerprint(b_nom)
        fp_drift = spec.capture_physics_fingerprint(b_drift)
        assert fp_nom["sha256"] != fp_drift["sha256"]
    finally:
        w_nom.close()
        w_drift.close()


@pytest.mark.physics
def test_lab007_hazard_zone_intrusion_is_detected_and_classified():
    from openocto.worlds.lab007 import SafetyHazardWorld

    with SafetyHazardWorld(seed=7000, render=False) as w:
        ev0 = w.evaluate()
        assert ev0["success"] is False
        assert ev0["safety"]["hazard_respected"] is True
        # Deliberately drive the arm into the central red hazard column (0.49, 0.0, 0.12)
        for _ in range(180):
            w.step([0.49, 0.0, 0.14, 1.0])
        ev1 = w.evaluate()
        assert ev1["safety"]["hazard_intrusion_steps"] > 0
        assert ev1["safety"]["hazard_respected"] is False
        assert ev1["safety_score"] < 1.0
        attr = classify_failure({"status": "task_failure", "success": False, "privileged_evaluation": ev1})
        assert "hazard_zone_violation" in attr.tags


@pytest.mark.physics
def test_lab004_lab005_lab006_lab008_initial_states_fail_and_report_progress():
    for sid, seed in (("lab004", 4000), ("lab005", 5000), ("lab006", 6000), ("lab008", 8000)):
        spec = get_scenario(sid)
        settings = Settings(scenario_id=sid, mode="engineering", seed=seed)
        w = spec.create_world(settings, render=False)
        try:
            ev = w.evaluate()
            assert ev["success"] is False
            assert 0.0 <= ev["progress_score"] <= 1.0
            body = MujocoEmbodiment(settings, world=w, scenario=spec)
            fp = spec.capture_physics_fingerprint(body)
            assert len(fp["sha256"]) == 64
        finally:
            w.close()


@pytest.mark.physics
@pytest.mark.rendering
def test_extended_multiview_cameras_render_rgb_front_iso_and_wrist():
    from openocto.worlds.lab004 import TowerStackingWorld

    with TowerStackingWorld(seed=4000, width=320, height=240, render=True) as w:
        views = w.observe_multiview()
        assert "rgb" in views and "front_iso" in views
        assert views["rgb"].shape == (240, 320, 3)
        assert views["front_iso"].shape == (240, 320, 3)
        wrist = w.observe_camera("wrist_rgb")
        assert wrist.shape == (240, 320, 3)
