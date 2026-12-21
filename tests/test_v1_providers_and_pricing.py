"""Offline wire & unit tests for multi-provider frontier VLMs, pricing, USD caps, and VLA HTTP."""
from __future__ import annotations

import json

import httpx
import numpy as np
import pytest
from inspect_robots import ActionSemantics, Box, CameraSpec, EmbodimentInfo, Observation, ObservationSpace, Scene, Target

from openocto.agents.contracts import Capability, TechnicalAbort
from openocto.agents.pricing import BudgetGuard, estimate_cost_usd, estimate_trial_cost, lookup_pricing
from openocto.agents.providers import (
    UniversalModelClient,
    UniversalVisualPolicy,
    extended_tool_schemas,
    redact_all_secrets,
    resolve_provider,
)
from openocto.agents.vla import VLAHttpPolicy
from openocto.config import Settings
from openocto.perception import CameraCalibration, RGBDFrame


def test_pricing_lookup_estimation_and_hard_usd_budget_guard():
    key, pricing = lookup_pricing("anthropic/claude-sonnet-4-6-20261001")
    assert key == "claude-sonnet-4-6" and pricing is not None
    est = estimate_cost_usd("claude-sonnet-4-6", {"input_tokens": 10_000, "output_tokens": 2_000})
    assert est["basis"] == "pricing_table"
    assert est["estimated_cost_usd"] == pytest.approx((10_000 * 3.0 + 2_000 * 15.0) / 1_000_000)

    override = estimate_cost_usd("custom-model", {"input_tokens": 1_000_000, "output_tokens": 1_000_000}, input_price_per_million=1.0, output_price_per_million=2.0)
    assert override["basis"] == "custom_override"
    assert override["estimated_cost_usd"] == pytest.approx(3.0)

    dry = estimate_trial_cost("gemini-2.5-pro", expected_turns=6)
    assert dry["estimated_cost_usd"] > 0 and dry["estimated_input_tokens"] > 0

    guard = BudgetGuard(max_usd=0.05)
    guard.record(0.03)
    guard.check()
    guard.record(0.03)
    with pytest.raises(TechnicalAbort, match="usd_budget_cap_reached"):
        guard.check()


def test_provider_auto_resolution_and_secret_redaction(monkeypatch):
    assert resolve_provider("auto", "claude-sonnet-4-6") == "anthropic"
    assert resolve_provider("auto", "gemini-2.5-pro") == "gemini"
    assert resolve_provider("auto", "openrouter/qwen/qwen3-vl-72b") == "openrouter"
    assert resolve_provider("auto", "gpt-5.4") == "openai"
    assert resolve_provider("auto", "vla://127.0.0.1:9000") == "vla-http"
    assert resolve_provider("auto", "qwen2.5-vl-72b") == "openai-compat"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-TEST_SECRET_TOKEN_999")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyTEST_GEMINI_SECRET_99999")
    cleaned = redact_all_secrets({"text": "leaked sk-ant-TEST_SECRET_TOKEN_999 and AIzaSyTEST_GEMINI_SECRET_99999", "x-api-key": "abc"})
    assert "TEST_SECRET_TOKEN" not in json.dumps(cleaned)
    assert "TEST_GEMINI_SECRET" not in json.dumps(cleaned)
    assert cleaned["x-api-key"] == "[REDACTED]"


def test_anthropic_gemini_and_openai_compat_wire_protocols():
    caps = (
        Capability("pick", "pick", "Pick block", requires_target=True, manipulation=True),
        Capability("push", "push", "Push puck", requires_target=True, manipulation=True),
        Capability("finish", "finish", "Finish", terminal=True),
    )
    schemas = extended_tool_schemas(caps)
    push_schema = next(s for s in schemas if s["function"]["name"] == "push")
    assert set(push_schema["function"]["parameters"]["required"]) == {"explanation", "start_target", "end_target"}

    # 1) Anthropic wire test
    anth_seen = []

    def anth_transport(request: httpx.Request) -> httpx.Response:
        anth_seen.append((str(request.url), dict(request.headers), json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-4-6",
                "content": [
                    {"type": "text", "text": "Selecting red block"},
                    {"type": "tool_use", "id": "toolu_1", "name": "pick", "input": {"explanation": "Pick red", "target": {"bbox": [0.2, 0.2, 0.4, 0.4], "point": [0.3, 0.3]}}},
                ],
                "usage": {"input_tokens": 500, "output_tokens": 90},
            },
        )

    anth = UniversalModelClient(provider="anthropic", model="claude-sonnet-4-6", api_key="sk-ant-test", transport=httpx.MockTransport(anth_transport))
    resp = anth.complete([{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "go"}, {"type": "image_base64", "data": "AAAA"}]}], schemas)
    assert resp.tool_calls[0].name == "pick"
    assert resp.usage["total_tokens"] == 590
    assert anth_seen[0][0].endswith("/v1/messages")
    assert anth_seen[0][2]["tool_choice"]["disable_parallel_tool_use"] is True
    anth.close()

    # 2) Gemini wire test
    gem_seen = []

    def gem_transport(request: httpx.Request) -> httpx.Response:
        gem_seen.append((str(request.url), json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "modelVersion": "gemini-2.5-pro",
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"functionCall": {"name": "finish", "args": {"explanation": "All done"}}}
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 420, "candidatesTokenCount": 30, "totalTokenCount": 450},
            },
        )

    gem = UniversalModelClient(provider="gemini", model="gemini-2.5-pro", api_key="AIzaTest", transport=httpx.MockTransport(gem_transport))
    resp = gem.complete([{"role": "system", "content": "sys"}, {"role": "user", "content": "check"}], schemas)
    assert resp.tool_calls[0].name == "finish"
    assert resp.usage["total_tokens"] == 450
    assert ":generateContent" in gem_seen[0][0]
    gem.close()

    # 3) OpenRouter / OpenAI-Compat wire test with 429 retry
    attempts = {"n": 0}

    def compat_transport(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, json={"error": "rate_limit"})
        return httpx.Response(
            200,
            json={
                "model": "qwen/qwen3-vl-72b",
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "finish", "arguments": '{"explanation":"done"}'}}
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 300, "completion_tokens": 25, "total_tokens": 325, "cost": 0.0002},
            },
        )

    compat = UniversalModelClient(provider="openrouter", model="openrouter/qwen/qwen3-vl-72b", api_key="or-key", max_retries=2, transport=httpx.MockTransport(compat_transport))
    resp = compat.complete([{"role": "user", "content": "test"}], schemas)
    assert attempts["n"] == 2
    assert resp.tool_calls[0].name == "finish"
    assert resp.reported_cost_usd == pytest.approx(0.0002)
    compat.close()


def test_universal_visual_policy_dual_target_push_multiview_and_budget_cap():
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    frame = RGBDFrame(rgb, np.ones((24, 32), dtype=np.float32), CameraCalibration(32, 24, 30, 30, 15.5, 11.5, np.eye(4)))
    plans = []

    def plan(op, pos):
        plans.append((op, pos))
        return np.tile([0.4, 0.0, 0.1, 0.0], (5, 1))

    call_log = []

    def transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        call_log.append(body)
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-4-6",
                "content": [
                    {
                        "type": "tool_use",
                        "id": f"tu_{len(call_log)}",
                        "name": "push",
                        "input": {
                            "explanation": "Push wide puck",
                            "start_target": {"bbox": [0.1, 0.1, 0.4, 0.4], "point": [0.25, 0.25]},
                            "end_target": {"bbox": [0.6, 0.6, 0.9, 0.9], "point": [0.75, 0.75]},
                        },
                    }
                ],
                "usage": {"input_tokens": 50_000, "output_tokens": 10_000},
            },
        )

    client = UniversalModelClient(provider="anthropic", model="claude-sonnet-4-6", api_key="sk-ant-x", transport=httpx.MockTransport(transport))
    settings = Settings(scenario_id="lab006", provider="anthropic", model="claude-sonnet-4-6", max_usd_budget=0.10, multiview=True)
    policy = UniversalVisualPolicy(settings, frame=lambda: frame, plan=plan, client=client)
    info = EmbodimentInfo("test", Box((4,), semantics=ActionSemantics("eef_abs_pose", gripper="continuous")), ObservationSpace((CameraSpec("rgb", 24, 32),)), control_hz=200)
    policy.bind(info)
    policy.reset(Scene("s", "Push puck", target=Target("secret", {"truth": "SECRET_TRUTH"})))

    obs = Observation(
        images={"rgb": rgb, "front_iso": rgb},
        state={"eef_pos": np.array([0.4, 0.0, 0.2]), "hidden_pose": np.array([9.9])},
        extra={"env_step": 0, "feedback": {"code": "ready", "success": True}},
    )
    chunk = policy.act(obs)
    assert len(chunk.actions) == 5
    assert plans[0][0] == "push" and len(plans[0][1]) == 2
    wire = json.dumps(call_log[0])
    assert "SECRET_TRUTH" not in wire and "hidden_pose" not in wire
    assert "Auxiliary camera view: front_iso" in wire

    # Second call must trip the hard USD cap (spent > $0.10 on turn 1!)
    with pytest.raises(TechnicalAbort, match="usd_budget_cap_reached"):
        policy.act(obs)
    policy.close()


def test_vla_http_policy_continuous_chunk_and_visual_skill_modes():
    rgb = np.zeros((24, 32, 3), dtype=np.uint8)
    frame = RGBDFrame(rgb, np.ones((24, 32), dtype=np.float32), CameraCalibration(32, 24, 30, 30, 15.5, 11.5, np.eye(4)))
    responses = iter(
        [
            {"mode": "action_chunk", "actions": [[0.4, 0.0, 0.2, 1.0], [0.42, 0.0, 0.2, 0.0]], "finish": False},
            {"mode": "visual_skill", "operation": "finish", "explanation": "VLA complete"},
        ]
    )

    def vla_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/reset"):
            return httpx.Response(200, json={"ok": True})
        body = json.loads(request.content)
        assert "rgb" in body["images"]
        assert "secret_truth" not in json.dumps(body)
        return httpx.Response(200, json=next(responses))

    settings = Settings(scenario_id="lab002", provider="vla-http", model="vla://127.0.0.1:9999")
    policy = VLAHttpPolicy(
        settings,
        frame=lambda: frame,
        plan=lambda op, pos: np.array([[0.4, 0.0, 0.2, 1.0]]),
        transport=httpx.MockTransport(vla_transport),
    )
    info = EmbodimentInfo("vla", Box((4,), low=np.zeros(4), high=np.ones(4), semantics=ActionSemantics("eef_abs_pose", gripper="continuous")), ObservationSpace((CameraSpec("rgb", 24, 32),)), control_hz=200)
    policy.bind(info)
    policy.reset(Scene("s", "Move block", target=Target("secret", {"secret_truth": "NO_LEAK"})))
    obs = Observation(images={"rgb": rgb}, state={"eef_pos": np.array([0.4, 0.0, 0.2])}, extra={"env_step": 0})
    chunk1 = policy.act(obs)
    assert len(chunk1.actions) == 2 and chunk1.actions[0].meta["operation"] == "vla_chunk"
    chunk2 = policy.act(obs)
    assert chunk2.actions[-1].meta["openocto_finish"] is True
    policy.close()
