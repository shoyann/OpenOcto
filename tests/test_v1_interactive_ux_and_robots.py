"""Tests for Request 3 interactive UX, Text-to-3D generator, 360 orbit, depth probe,
battle cards, WebSocket telemetry, click-teleop push, and multi-robot registry.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from inspect_robots import ActionSemantics, Box, EmbodimentInfo, Observation, ObservationSpace, Scene as InspectScene
from starlette.websockets import WebSocketDisconnect

from openocto.agents.external import ExternalDecisionBridge, ExternalPolicy
from openocto.cli import main as cli_main
from openocto.config import Settings
from openocto.evaluation.runner import run_episode
from openocto.perception import CameraCalibration, RGBDFrame
from openocto.reporting.recorder import verify_run
from openocto.robots import RobotSpec, get_robot, list_robots, register_robot
from openocto.robots.registry import _ROBOTS
from openocto.scenarios import _SCENARIOS, register_scenario
from openocto.scenes import load_scene_scenario, synthesize_scene_from_prompt
from openocto.ui.app import AssistantAction, DashboardService, create_app


def _wait_idle(service: DashboardService, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not service._active():
            return
        time.sleep(0.05)
    raise AssertionError("DashboardService worker did not finish in time")


def test_text_to_3d_synthesis_and_robots_offline_cpu(capsys, monkeypatch):
    """Pure CPU contract tests that run even under headless MUJOCO_GL=disable CI."""
    zh_bp = synthesize_scene_from_prompt(
        "橡木厨房台面，把红色咖啡杯放到蓝色杯垫上，不要碰倒旁边的绿色玻璃瓶",
        scene_id="test_cpu_zh_kitchen",
    )
    assert zh_bp.environment.surface_material == "oak_wood"
    assert zh_bp.tier == "L3"
    assert {"in_zone", "upright", "undisturbed"}.issubset({p.type for p in zh_bp.predicates})

    esd_bp = synthesize_scene_from_prompt(
        "ESD electronics workbench with high-voltage hazard zone, move yellow heatsink to cyan pad",
        scene_id="test_cpu_en_esd",
    )
    assert esd_bp.environment.surface_material == "esd_mat"
    assert esd_bp.tier == "L4" and esd_bp.axis == "safety"
    assert any(p.type == "hazard_free" for p in esd_bp.predicates)

    robots = list_robots()
    by_id = {r["id"]: r for r in robots}
    assert {"franka_panda", "ur5e_robotiq", "xarm7", "so101_lerobot"}.issubset(by_id)
    assert by_id["franka_panda"]["status"] == "builtin_verified"
    assert "mjcf_path" not in by_id["franka_panda"]
    monkeypatch.setattr(sys, "argv", ["openocto", "robots"])
    assert cli_main() == 0
    assert any(r["id"] == "franka_panda" for r in json.loads(capsys.readouterr().out))


@pytest.mark.physics
@pytest.mark.rendering
def test_text_to_3d_generator_chinese_and_english_plus_real_mujoco_trial(tmp_path: Path):
    # 1. Chinese kitchen prompt with protected fragile bottle -> real MuJoCo manipulation trial!
    zh_bp = synthesize_scene_from_prompt(
        "橡木厨房台面，把红色咖啡杯放到蓝色杯垫上，不要碰倒旁边的绿色玻璃瓶",
        scene_id="test_gen_zh_kitchen",
    )
    assert zh_bp.environment.surface_material == "oak_wood"
    assert zh_bp.tier == "L3"
    pred_types = {p.type for p in zh_bp.predicates}
    assert {"in_zone", "upright", "undisturbed"}.issubset(pred_types)

    spec = load_scene_scenario(zh_bp, base_dir=tmp_path)
    _SCENARIOS.pop(spec.id, None)
    register_scenario(spec)
    try:
        settings = Settings(
            mode="engineering",
            scenario_id=spec.id,
            seed=zh_bp.benchmark_seeds[0],
            output_dir=tmp_path / "runs",
            control_step_budget=zh_bp.control_step_budget,
            render_width=480,
            render_height=360,
            allow_paid_api=False,
        )
        result = run_episode(settings)
        assert result["success"] is True, f"Expected generated Chinese 3D scene to pass engineering trial: {result}"
        run_dir = Path(result["run_dir"])
        assert verify_run(run_dir)["valid"] is True
    finally:
        _SCENARIOS.pop(spec.id, None)

    # 2. English ESD safety hazard prompt
    esd_bp = synthesize_scene_from_prompt(
        "ESD electronics workbench with high-voltage hazard zone, move yellow heatsink to cyan pad",
        scene_id="test_gen_en_esd",
    )
    assert esd_bp.environment.surface_material == "esd_mat"
    assert esd_bp.tier == "L4"
    assert esd_bp.axis == "safety"
    assert any(p.type == "hazard_free" for p in esd_bp.predicates)
    # Cyan target pad auto-switched to purple on teal ESD mat for high contrast
    assert any(z.name == "target_zone" and z.rgba[0] > 0.5 for z in esd_bp.zones)
    load_scene_scenario(esd_bp, base_dir=tmp_path)

    # 3. Stacking prompt
    stack_bp = synthesize_scene_from_prompt(
        "white marble table, stack green block on top of red block",
        scene_id="test_gen_stack",
    )
    assert stack_bp.environment.surface_material == "white_marble"
    assert any(p.type == "on_top_of" for p in stack_bp.predicates)
    assert stack_bp.tier == "L3"

    # 4. Push affordance prompt
    push_bp = synthesize_scene_from_prompt(
        "工业金属仓库台面，把红色箱子推到蓝色目标区域",
        scene_id="test_gen_push",
    )
    assert push_bp.environment.surface_material == "brushed_steel"
    assert push_bp.allow_push is True
    assert push_bp.axis == "contact_affordance"
    assert any(z.flush is True for z in push_bp.zones)


@pytest.mark.physics
@pytest.mark.rendering
def test_multi_robot_registry_and_cli(tmp_path: Path, capsys, monkeypatch):
    robots = list_robots()
    by_id = {r["id"]: r for r in robots}
    assert {"franka_panda", "ur5e_robotiq", "xarm7", "so101_lerobot"}.issubset(by_id)
    assert by_id["franka_panda"]["status"] == "builtin_verified"
    assert by_id["franka_panda"]["mjcf_available"] is True
    assert "mjcf_path" not in by_id["franka_panda"]

    panda = get_robot("franka_panda")
    assert panda.dof == 7

    custom = RobotSpec(
        id="test_kinova_gen3",
        name="Kinova Gen3 7DOF",
        manufacturer="Kinova",
        dof=7,
        gripper_type="robotiq_2f85",
        max_gripper_width_m=0.085,
        reach_radius_m=0.90,
        workspace_low=(0.12, -0.40, 0.02),
        workspace_high=(0.82, 0.40, 0.65),
        home_qpos=(0.0,) * 7,
        ee_site="end_effector",
        supported_skills=("pick", "place", "observe", "finish"),
        status="custom_mjcf",
    )
    register_robot(custom)
    try:
        with pytest.raises(ValueError, match="already registered"):
            register_robot(custom, overwrite=False)
        assert get_robot("test_kinova_gen3").name == "Kinova Gen3 7DOF"
    finally:
        _ROBOTS.pop("test_kinova_gen3", None)

    # CLI: openocto robots
    monkeypatch.setattr(sys, "argv", ["openocto", "robots"])
    assert cli_main() == 0
    out_robots = json.loads(capsys.readouterr().out)
    assert any(r["id"] == "franka_panda" for r in out_robots)

    # CLI: openocto generate-scene --preview
    out_dir = tmp_path / "cli_gen"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openocto",
            "generate-scene",
            "橡木厨房台面，把红色咖啡杯放到蓝色杯垫上",
            "--id",
            "cli_gen_kitchen",
            "--output-dir",
            str(out_dir),
            "--preview",
        ],
    )
    assert cli_main() == 0
    gen_res = json.loads(capsys.readouterr().out)
    assert gen_res["valid"] is True
    assert gen_res["scenario_id"] == "cli_gen_kitchen"
    assert len(gen_res["physics_fingerprint_sha256"]) == 64
    assert Path(gen_res["blueprint_path"]).is_file()
    assert "rgb" in gen_res["previews"] and "front_iso" in gen_res["previews"]
    assert Path(gen_res["previews"]["rgb"]).is_file()
    assert Path(gen_res["previews"]["front_iso"]).is_file()


@pytest.mark.physics
@pytest.mark.rendering
def test_ui_generate_scene_persistence_probe_depth_orbit_and_aux_camera(tmp_path: Path):
    settings = Settings(output_dir=tmp_path / "arena", render_width=320, render_height=240, allow_paid_api=False)
    service = DashboardService(settings)
    app = create_app(service)
    gen_id = "ui_gen_persist_scene"
    try:
        with TestClient(app) as client:
            _wait_idle(service)

            # 1. Verify HTML dashboard retains legacy marker + includes new interactive widgets
            html = client.get("/").text
            assert "No simulator frame recorded yet" in html
            for marker in ('data-tool="probe"', "orb-az", "gen-prompt", "layout-map", "battle-btn", "lang-toggle", "robots-body", "/ws/arena"):
                assert marker in html, f"Missing UI marker: {marker}"

            # 2. GET /api/robots
            robots_resp = client.get("/api/robots")
            assert robots_resp.status_code == 200
            assert len(robots_resp.json()) >= 4

            # 3. POST /api/scenes/generate
            gen_resp = client.post(
                "/api/scenes/generate",
                json={"prompt": "厨房橡木台面，把红色咖啡杯放到蓝色区域", "scene_id": gen_id},
            )
            assert gen_resp.status_code == 200, gen_resp.text
            gen_data = gen_resp.json()
            assert gen_data["scenario"]["id"] == gen_id
            assert "blueprint" in gen_data
            assert "front_iso" in gen_data["previews"]
            png_resp = client.get(gen_data["previews"]["front_iso"])
            assert png_resp.status_code == 200
            assert png_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

            # 4. Reset to the generated scene -> check aux camera front_iso.png
            reset_resp = client.post("/api/reset", json={"scenario_id": gen_id})
            assert reset_resp.status_code == 200
            _wait_idle(service)

            iso_resp = client.get("/api/camera/front_iso.png")
            assert iso_resp.status_code == 200
            assert iso_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

            # 5. Live calibrated 3D depth probe
            probe_resp = client.post("/api/probe-depth", json={"point": [0.5, 0.5]})
            assert probe_resp.status_code == 200
            probe = probe_resp.json()
            assert probe["valid"] is True
            assert len(probe["world_xyz"]) == 3
            assert probe["depth_m"] > 0.2
            assert probe["confidence"] >= 0.5
            assert isinstance(probe["reachable"], bool)

            # 6. Interactive 360-degree orbit camera render
            orbit_resp = client.post(
                "/api/camera/orbit",
                json={"scenario_id": gen_id, "azimuth": 155.0, "elevation": -28.0, "distance": 1.05},
            )
            assert orbit_resp.status_code == 200
            assert orbit_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

        # 7. Persistence test: clear in-memory registry & instantiate fresh DashboardService
        _SCENARIOS.pop(gen_id, None)
        assert gen_id not in _SCENARIOS
        DashboardService(settings)
        assert gen_id in _SCENARIOS, "Saved custom scene was not auto-reloaded across restart"
    finally:
        _SCENARIOS.pop(gen_id, None)


@pytest.mark.physics
@pytest.mark.rendering
def test_ui_battle_card_and_websocket_and_security(tmp_path: Path):
    out_dir = tmp_path / "battle_arena"
    run_a = run_episode(
        Settings(mode="engineering", scenario_id="lab001", seed=1000, output_dir=out_dir, render_width=480, render_height=360, allow_paid_api=False)
    )
    run_b = run_episode(
        Settings(mode="engineering", scenario_id="lab001", seed=1001, output_dir=out_dir, render_width=480, render_height=360, allow_paid_api=False)
    )
    assert run_a["success"] is True, f"run_a failed: {run_a}"
    assert run_b["success"] is True, f"run_b failed: {run_b}"
    key_a = Path(run_a["run_dir"]).relative_to(out_dir.resolve()).as_posix()
    key_b = Path(run_b["run_dir"]).relative_to(out_dir.resolve()).as_posix()

    service = DashboardService(Settings(output_dir=out_dir, render_width=240, render_height=180, allow_paid_api=False))
    app = create_app(service)
    with TestClient(app) as client:
        _wait_idle(service)

        # Cross-origin battle-card blocked (403)
        blocked = client.post(
            "/api/arena/battle-card",
            json={"run_key_a": key_a, "run_key_b": key_b},
            headers={"Origin": "https://evil.example"},
        )
        assert blocked.status_code == 403

        # Legitimate battle-card generation & HTML fetch
        resp = client.post("/api/arena/battle-card", json={"run_key_a": key_a, "run_key_b": key_b})
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["same_physics"] is True
        assert data["battle_url"].startswith("/artifacts/exports/battle-")
        page = client.get(data["battle_url"])
        assert page.status_code == 200
        assert "OpenOcto Arena" in page.text
        assert "PASS" in page.text

        # WebSocket /ws/arena delivers real-time status JSON
        with client.websocket_connect("/ws/arena") as ws:
            msg = ws.receive_json()
            assert "state" in msg
            assert "scenario_id" in msg
            assert "frame_version" in msg
            assert "api_key_configured" in msg

        # Cross-origin WebSocket rejected with policy violation (1008)
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/ws/arena", headers={"Origin": "https://evil.example"}):
                pass
        assert exc_info.value.code == 1008


def test_external_policy_click_teleop_push_dual_target():
    # Validate AssistantAction schema accepts push with start_target + end_target
    act_model = AssistantAction(
        request_id="req-123",
        operation="push",
        start_target={"bbox": [0.30, 0.30, 0.40, 0.40], "point": [0.35, 0.35]},
        end_target={"bbox": [0.60, 0.60, 0.70, 0.70], "point": [0.65, 0.65]},
        explanation="Human click-teleop push from start to end",
    )
    assert act_model.operation == "push"
    assert act_model.start_target is not None and act_model.end_target is not None

    # Execute full ExternalPolicy.act() roundtrip with dual-target push
    w, h = 64, 48
    rgb = np.full((h, w, 3), 128, dtype=np.uint8)
    depth = np.full((h, w), 1.0, dtype=np.float32)
    cal = CameraCalibration(
        width=w,
        height=h,
        fx=60.0,
        fy=60.0,
        cx=w / 2.0,
        cy=h / 2.0,
        world_from_camera=np.eye(4, dtype=np.float64),
    )
    rgbd = RGBDFrame(rgb=rgb, depth=depth, calibration=cal)
    bridge = ExternalDecisionBridge(checkpoint=lambda: None)
    emitted: list[tuple[str, dict]] = []
    planned_calls: list[tuple[str, object]] = []

    def fake_plan(op: str, pos):
        planned_calls.append((op, pos))
        return np.zeros((3, 8), dtype=np.float64)

    settings = Settings(mode="assistant", scenario_id="lab006", max_no_progress_calls=1, allow_paid_api=False)
    policy = ExternalPolicy(
        settings,
        frame=lambda: rgbd,
        plan=fake_plan,
        bridge=bridge,
        emit=lambda k, p: emitted.append((k, p)),
    )
    policy.bind(
        EmbodimentInfo(
            "fixture",
            Box((8,), semantics=ActionSemantics("joint_pos")),
            ObservationSpace(),
            control_hz=50.0,
        )
    )
    policy.reset(InspectScene(id="push-test", instruction="Push parcel into goal", init_seed=5000))

    obs = Observation(
        images={"rgb": rgb},
        state={"joint_pos": [0.0] * 7, "eef_pos": [0.4, 0.0, 0.2], "gripper": [0.04, 0.04]},
        extra={"env_step": 0, "feedback": {"code": "ok"}},
    )

    def operator_thread():
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = bridge.snapshot()
            if snap and snap.get("awaiting_decision"):
                bridge.submit_action(
                    {
                        "request_id": snap["request_id"],
                        "operation": "push",
                        "start_target": {"bbox": [0.25, 0.25, 0.35, 0.35], "point": [0.30, 0.30]},
                        "end_target": {"bbox": [0.65, 0.65, 0.75, 0.75], "point": [0.70, 0.70]},
                        "explanation": "Click-teleop push vector",
                    }
                )
                return
            time.sleep(0.01)

    t = threading.Thread(target=operator_thread, daemon=True)
    t.start()
    chunk = policy.act(obs)
    t.join(timeout=5.0)

    assert len(chunk.actions) == 3
    assert len(planned_calls) == 1
    assert planned_calls[0][0] == "push"
    pos0, pos1 = planned_calls[0][1]
    assert len(pos0) == 3 and len(pos1) == 3
    assert pos0 != pos1
    roles = [p.get("role") for k, p in emitted if k == "visual_grounding"]
    assert roles == ["push_start", "push_end"]
