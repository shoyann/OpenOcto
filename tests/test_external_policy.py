"""Bridge contract tests. Test-fixture commands are not assistant experiment evidence."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from inspect_robots import ActionSemantics, Box, EmbodimentInfo, Observation, ObservationSpace, Scene, Target

from openocto.agents.external import ExternalPolicy
from openocto.config import Settings
from openocto.evaluation.runner import RunControl, preflight, run_episode
from openocto.perception import CameraCalibration, RGBDFrame


def wait_snapshot(control, *, after=None):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        snapshot = control.bridge_observation()
        if snapshot and snapshot["awaiting_decision"] and snapshot["request_id"] != after:
            return snapshot
        time.sleep(.005)
    pytest.fail("External policy did not publish an observation")


def fixture_policy():
    control = RunControl()
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    frame = RGBDFrame(rgb, np.ones((24, 32), dtype=np.float32), CameraCalibration(32, 24, 30, 30, 15.5, 11.5, np.eye(4)))
    plans = []

    def plan(operation, point):
        plans.append((operation, point))
        return np.tile([.4, 0, .1, 1.0], (3, 1))

    policy = ExternalPolicy(Settings(mode="assistant"), frame=lambda: frame, plan=plan, bridge=control.bridge)
    policy.bind(EmbodimentInfo("fixture", Box((4,), semantics=ActionSemantics("eef_abs_pose")), ObservationSpace(), control_hz=200))
    policy.reset(Scene("fixture", "Sort the visible vials", target=Target("secret", {"ground_truth": "TRUTH_CANARY"}), metadata={"solution": "SOLUTION_CANARY"}))
    observation = Observation(images={"rgb": rgb}, state={"eef_pos": np.array([.4, 0, .1]), "object_poses": np.array([999.])}, extra={"ground_truth": "TRUTH_CANARY", "success": True, "feedback": {"code": "ready", "object_identity": "HIDDEN_ID"}})
    return control, policy, observation, plans


def target_command(snapshot, operation="pick"):
    return {"request_id": snapshot["request_id"], "operation": operation, "target": {"bbox": [.2, .2, .8, .8], "point": [.5, .5]}, "explanation": "Offline bridge fixture, not an actual assistant decision"}


def test_four_external_decisions_use_visual_targets_not_scripted_classification():
    control, policy, observation, plans = fixture_policy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        prior = None
        for operation in ("pick", "place", "pick", "place"):
            future = pool.submit(policy.act, observation)
            snapshot = wait_snapshot(control, after=prior)
            control.submit_action(target_command(snapshot, operation))
            chunk = future.result(timeout=2)
            assert len(chunk) == 3
            assert chunk.inference_latency_s is None
            assert chunk.actions[-1].meta["skill_end"]
            prior = snapshot["request_id"]
    assert [operation for operation, _ in plans] == ["pick", "place", "pick", "place"]
    assert policy.external_decisions == policy.attempts == 4
    assert policy.calls == 0 and policy.inference_seconds == 0
    assert policy.external_waiting_seconds > 0


def test_bridge_allowlist_no_privileged_state_or_mutable_alias():
    control, policy, observation, _ = fixture_policy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(policy.act, observation)
        snapshot = wait_snapshot(control)
        text = json.dumps(snapshot)
        for forbidden in ("TRUTH_CANARY", "SOLUTION_CANARY", "HIDDEN_ID", "object_poses", '"success"'):
            assert forbidden not in text
        snapshot["feedback"]["code"] = "MUTATED"
        assert control.bridge_observation()["feedback"]["code"] == "ready"
        control.submit_action(target_command(snapshot))
        future.result(timeout=2)
    assert "TRUTH_CANARY" not in json.dumps(policy.transcript())
    assert "SOLUTION_CANARY" not in json.dumps(policy.transcript())


def test_invalid_selection_returns_error_and_new_request_without_motion():
    control, policy, observation, plans = fixture_policy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(policy.act, observation)
        old = wait_snapshot(control)
        command = target_command(old)
        command["target"]["point"] = [2.0, .5]
        control.submit_action(command)
        fresh = wait_snapshot(control, after=old["request_id"])
        assert fresh["last_error"]
        assert not plans
        with pytest.raises(ValueError, match="Stale"):
            control.submit_action(target_command(old))
        control.submit_action(target_command(fresh))
        with pytest.raises(ValueError, match="No external"):
            control.submit_action(target_command(fresh))
        future.result(timeout=2)
    assert policy.external_decisions == 2 and len(plans) == 1


def test_wait_is_interruptible_and_pause_does_not_execute_queued_command():
    control, policy, observation, plans = fixture_policy()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(policy.act, observation)
        snapshot = wait_snapshot(control)
        control.paused.set()
        control.submit_action(target_command(snapshot))
        time.sleep(.08)
        assert not plans and not future.done()
        control.cancel()
        with pytest.raises(KeyboardInterrupt):
            future.result(timeout=2)
    assert control.bridge_observation()["awaiting_decision"] is False


@pytest.mark.physics
@pytest.mark.rendering
def test_external_real_physics_budget_and_zero_api_calls(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    control = RunControl()

    def callback(kind, payload):
        if kind == "status" and payload.get("state") == "waiting_for_operator":
            snapshot = control.bridge_observation()
            control.submit_action({"request_id": snapshot["request_id"], "operation": "observe", "explanation": "Unit-test hold step; not a real assistant experiment"})

    settings = Settings(mode="assistant", output_dir=tmp_path, control_step_budget=3, render_width=320, render_height=240)
    assert preflight(settings) is None
    result = run_episode(settings, control=control, on_event=callback)
    assert result["status"] == "budget_exhausted", result
    assert result["control_steps"] == result["external_decisions"] == 3
    assert result["model_calls"] == result["http_requests"] == result["inference_seconds"] == 0
    assert result["model"] == "codex-session/external"
    assert result["live_model"] is False and result["benchmark_eligible"] is False
    assert result["api_cost_usd"] == 0.0


@pytest.mark.physics
@pytest.mark.rendering
def test_external_modified_instruction_is_exploratory(tmp_path):
    control = RunControl()

    def callback(kind, payload):
        if kind == "status" and payload.get("state") == "waiting_for_operator":
            control.submit_action({"request_id": payload["request_id"], "operation": "observe", "explanation": "Offline exploratory hold fixture"})

    result = run_episode(Settings(mode="assistant", instruction="Inspect the bench only", output_dir=tmp_path, control_step_budget=1, render_width=320, render_height=240), control=control, on_event=callback)
    assert result["mode"] == "assistant" and result["scoring_mode"] == "sandbox"
    assert result["success"] is None
