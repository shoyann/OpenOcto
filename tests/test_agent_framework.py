"""Offline wire/contract tests; responses here are fixtures, never GPT evidence."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from inspect_robots import ActionSemantics, Box, CameraSpec, EmbodimentInfo, Observation, ObservationSpace, Scene, Target
from inspect_robots.rollout import TrialRecord
from inspect_robots_agent import AssistantMessage, Provider, ResponsesClient

from openocto.agents.gpt import MeteredTransport, TechnicalAbort, VisualPolicy, public_observation, redact, tool_schemas
from openocto.config import Settings
from openocto.evaluation.runner import RunControl, preflight, run_episode
from openocto.evaluation.scoring import LabScorer, classify_outcome
from openocto.perception import CameraCalibration, RGBDFrame


def message(name="pick", args=None, call_id="call_1"):
    args = args or {"target": {"bbox": [.2, .2, .8, .8], "point": [.5, .5]}, "explanation": "Select visible vial"}
    return AssistantMessage(None, (SimpleNamespace(id=call_id, name=name, arguments=json.dumps(args), extra_content=None),))


class ClientFixture:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.prompts = []

    def complete(self, history, tools):
        self.prompts.append(json.dumps(history))
        return next(self.messages)


def policy_fixture(messages, **settings):
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    frame = RGBDFrame(rgb, np.ones((24, 32), dtype=np.float32), CameraCalibration(32, 24, 30, 30, 15.5, 11.5, np.eye(4)))
    client = ClientFixture(messages)
    plans = []

    def plan(operation, position):
        plans.append((operation, position))
        return np.tile([.4, 0, .1, 1.0], (300, 1))

    policy = VisualPolicy(Settings(**settings), frame=lambda: frame, plan=plan, client=client)
    info = EmbodimentInfo("contract", Box((4,), semantics=ActionSemantics("eef_abs_pose", gripper="continuous")), ObservationSpace((CameraSpec("rgb", 24, 32),)), control_hz=200)
    policy.bind(info)
    policy.reset(Scene("fixture", "Sort the visible vials", target=Target("secret", {"ground_truth_color": "SENTINEL_TRUTH"}), metadata={"pose": "SENTINEL_POSE"}))
    observation = Observation(images={"rgb": rgb}, state={"eef_pos": np.array([.4, 0, .1]), "object_pose": np.array([999.])}, extra={"env_step": 0, "success": True, "ground_truth": "SENTINEL_TRUTH", "feedback": {"code": "ready", "object_labels": "SENTINEL_LABELS", "success": True}})
    return policy, client, plans, observation


def test_public_prompt_uses_allowlist_and_never_scene_target():
    policy, client, plans, observation = policy_fixture([message()])
    chunk = policy.act(observation)
    prompt = client.prompts[0]
    for forbidden in ("SENTINEL_TRUTH", "SENTINEL_POSE", "SENTINEL_LABELS", "object_pose", '"success"'):
        assert forbidden not in prompt
    assert len(chunk.actions) == 300
    assert chunk.actions[-1].meta["skill_end"] is True
    assert plans[0][0] == "pick"
    assert public_observation(observation)["feedback"] == {"code": "ready"}


def test_validation_recovery_exceeds_two_retries_and_retains_history():
    bad = {"target": {"bbox": [.2, .2, .8, .8], "point": [1.1, .5]}, "explanation": "Try another image point"}
    policy, client, plans, observation = policy_fixture([*(message(args=bad, call_id=f"bad{i}") for i in range(5)), message(call_id="valid")])
    chunk = policy.act(observation)
    assert len(chunk) == 300
    assert policy.calls == 6
    assert len(plans) == 1
    assert sum(item["role"] == "tool" for item in policy.messages) == 5
    assert "bad0" in client.prompts[-1]


def test_pending_result_does_not_leak_privileged_feedback():
    policy, client, _, observation = policy_fixture([message(), message("observe_scene", {"explanation": "Check the outcome"}, "call_2")])
    policy.act(observation)
    after = Observation(images=observation.images, state=observation.state, extra={"env_step": 300, "feedback": {"code": "empty_gripper", "grasp_detected": False, "success": False, "object_identity": "HIDDEN_NAME"}})
    policy.act(after)
    assert "empty_gripper" in client.prompts[-1]
    assert "HIDDEN_NAME" not in client.prompts[-1]
    assert '"success"' not in client.prompts[-1]


def test_loop_guards_are_technical_aborts_not_task_verdicts():
    empty = AssistantMessage("No tool selected", ())
    policy, _, _, observation = policy_fixture([empty] * 3, max_no_progress_calls=3)
    with pytest.raises(TechnicalAbort, match="no_progress_tool_loop"):
        policy.act(observation)
    assert policy.calls == 3
    policy, _, _, observation = policy_fixture([empty], max_model_calls=1)
    with pytest.raises(TechnicalAbort, match="model_call_guard"):
        policy.act(observation)


def test_official_responses_wire_and_usage_are_real_http_attempt_counts():
    requests = []

    def transport(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "completed", "output": [{"type": "function_call", "call_id": "fixture", "name": "observe_scene", "arguments": '{"explanation":"fixture"}'}], "usage": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20}})

    meter = MeteredTransport(700, httpx.MockTransport(transport))
    client = ResponsesClient(Provider("https://api.openai.com/v1", "fixture-key", "gpt-4.1"), max_retries=1, transport=meter)
    result = client.complete([{"role": "user", "content": "Offline fixture"}], tool_schemas())
    assert result.tool_calls[0].name == "observe_scene"
    assert meter.calls == 1 and meter.usage == {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20}
    assert requests[0]["max_output_tokens"] == 700
    assert requests[0]["parallel_tool_calls"] is False
    assert "reasoning" not in requests[0]
    assert all(tool["strict"] is True for tool in requests[0]["tools"])
    client.close()


@pytest.mark.parametrize("model,effort,expected", [("gpt-6.1-sol", "low", {"effort": "low"}), ("gpt-5.4", "high", {"effort": "high"}), ("gpt-4.1", "low", None), ("gpt-6.1-sol", None, None)])
def test_reasoning_is_sent_only_to_configured_reasoning_families(model, effort, expected):
    requests = []

    def transport(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "completed", "output": []})

    meter = MeteredTransport(4096, httpx.MockTransport(transport), reasoning_effort=effort)
    client = ResponsesClient(Provider("https://api.openai.com/v1", "fixture-key", model), max_retries=1, transport=meter)
    client.complete([{"role": "user", "content": "Offline wire fixture"}], tool_schemas())
    assert requests[0].get("reasoning") == expected
    assert requests[0]["max_output_tokens"] == 4096
    client.close()


def test_transport_rejects_other_providers():
    meter = MeteredTransport(700, httpx.MockTransport(lambda _: pytest.fail("must not send")))
    with pytest.raises(RuntimeError, match="official OpenAI"):
        meter.handle_request(httpx.Request("POST", "https://example.com/v1/responses", json={}))
    assert meter.calls == 0


def test_transcript_has_references_not_image_or_secrets(monkeypatch):
    secret = "sk-test-VERY_SECRET_CREDENTIAL_123"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    policy, _, _, observation = policy_fixture([message()])
    policy.act(observation)
    policy.messages.append({"role": "assistant", "content": secret})
    audit = json.dumps(policy.transcript())
    assert secret not in audit and "data:image" not in audit
    assert "image_reference" in audit
    assert redact({"authorization": "Bearer secret", "api_key": "abc"}) == {"authorization": "[REDACTED]", "api_key": "[REDACTED]"}


def test_task_and_technical_outcomes_are_distinct():
    record = TrialRecord("fixture", 0, 1000, termination_reason="agent_finished", metadata={"privileged_evaluation": {"success": False, "stable": True, "real_actions": True}})
    assert classify_outcome(record, "benchmark")[:2] == ("task_failure", False)
    assert LabScorer("benchmark")(record, None).value is False
    assert LabScorer("sandbox")(record, None).value is None
    record.metadata["privileged_evaluation"]["success"] = True
    assert LabScorer("benchmark")(record, None).value is True
    record.status, record.error = "error", "TechnicalAbort: model_call_guard"
    assert classify_outcome(record, "benchmark")[:2] == ("technical_abort", None)
    assert LabScorer("benchmark")(record, None).value is None
    record.error = "SafetyAbort: physical_safety_constraint_violation"
    assert classify_outcome(record, "benchmark")[:2] == ("safety_abort", None)
    record.status = "cancelled"
    assert classify_outcome(record, "benchmark")[:2] == ("cancelled", None)


def test_preflight_and_cancel_are_non_paid_and_non_scored(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = Settings(mode="benchmark", output_dir=tmp_path)
    assert preflight(settings) == "paid_api_not_authorized"
    assert preflight(settings.model_copy(update={"allow_paid_api": True})) == "openai_api_key_missing"
    result = run_episode(settings)
    assert result["status"] == "blocked" and result["success"] is None
    assert result["model_calls"] == result["control_steps"] == result["initialization_physics_steps"] == 0
    control = RunControl()
    control.paused.set()
    control.cancel()
    assert not control.paused.is_set()
    with pytest.raises(KeyboardInterrupt):
        control.checkpoint()


@pytest.mark.physics
@pytest.mark.rendering
def test_actual_physics_budget_and_inspect_actions(tmp_path):
    result = run_episode(Settings(mode="engineering", output_dir=tmp_path, control_step_budget=17, render_width=320, render_height=240))
    assert result["status"] == "budget_exhausted", result
    assert result["control_steps"] == 17
    assert result["simulated_seconds"] == pytest.approx(17 * .005)
    assert result["initialization_physics_steps"] == 200
    assert result["live_model"] is False
    from pathlib import Path
    actions = list(Path(result["run_dir"]).glob("inspect/actions/**/*.jsonl"))
    assert len(actions) == 1
    assert len(actions[0].read_text().splitlines()) == 18  # header plus real steps


@pytest.mark.physics
@pytest.mark.rendering
def test_instruction_secret_cannot_leak_through_native_inspect_log(tmp_path, monkeypatch):
    secret = "sk-test-NATIVE_LOG_SECRET_3498234"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    result = run_episode(Settings(mode="engineering", output_dir=tmp_path, instruction=f"Sort vials. Accidental credential: {secret}", control_step_budget=1, render_width=320, render_height=240))
    assert result["status"] == "budget_exhausted", result
    assert secret not in json.dumps(result)
    from pathlib import Path
    assert Path(result["inspect_log"]).is_file()
    for file in Path(result["run_dir"]).rglob("*"):
        if file.suffix in {".json", ".jsonl", ".html"}:
            assert secret not in file.read_text(), str(file)
    assert preflight(Settings(allow_paid_api=True, model=f"gpt-{secret}")) == "official_gpt_model_required"


@pytest.mark.physics
def test_post_step_fault_still_counts_consumed_physics():
    from openocto.embodiments import MujocoEmbodiment
    from openocto.worlds.lab001 import PhysicsSafetyError
    from inspect_robots import Action
    from inspect_robots.errors import SafetyAbort
    world = SimpleNamespace(initialization_steps=0, control_steps=0,
                            action_low=(.10, -.36, .025, 0.),
                            action_high=(.80, .36, .60, 1.))

    def step(_):
        world.control_steps += 1
        raise PhysicsSafetyError("test fixture: error after completed physical step")

    world.step = step
    embodiment = MujocoEmbodiment(Settings(), world=world)
    with pytest.raises(SafetyAbort):
        embodiment.step(Action(np.array([.4, 0, .1, 1])))
    assert embodiment.steps == 1
