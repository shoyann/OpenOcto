"""Offline regressions for provider routing, request admission and checkpoint accounting."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from inspect_robots import Observation
from inspect_robots.errors import ConfigError

from openocto.agents.contracts import TechnicalAbort
from openocto.agents.providers import UniversalModelClient, UniversalVisualPolicy, provider_api_key
from openocto.agents.vla import VLAHttpPolicy
from openocto.config import Settings
from openocto.evaluation import runner, suite
from openocto.reporting.recorder import RunRecorder


def _policy(transport, **changes):
    settings = Settings(model="gpt-5.4", provider="openai", **changes)
    client = UniversalModelClient(provider="openai", model=settings.model, api_key="offline",
                                  transport=httpx.MockTransport(transport), reasoning_effort="low")
    policy = UniversalVisualPolicy(settings, frame=lambda: None, plan=None, client=client)
    policy.reset(SimpleNamespace(instruction="Finish"))
    return policy


def _obs():
    return Observation(images={"rgb": np.zeros((24, 32, 3), dtype=np.uint8)}, state={}, extra={})


def test_check_before_first_request_and_retries():
    send = Mock(return_value=httpx.Response(503))
    policy = _policy(send, max_usd_budget=0.000001)
    with pytest.raises(TechnicalAbort, match="usd_budget_cap_reached"):
        policy.act(_obs())
    send.assert_not_called()
    assert policy.calls == 0
    policy.client.close()

    policy = _policy(send, max_usd_budget=1)
    with pytest.raises(TechnicalAbort, match="api_error"):
        policy.act(_obs())
    assert send.call_count == 1
    assert send.call_args.args[0].url.path == "/v1/chat/completions"
    assert runner._decision_source(policy.settings, suite.get_scenario(policy.settings.scenario_id)) == "openai-chat-api"
    payload = json.loads(send.call_args.args[0].content)
    assert payload["max_completion_tokens"] == 4096 and payload["reasoning_effort"] == "low"
    assert "max_tokens" not in payload
    assert policy.cost_summary()["cost_unverified"]
    policy.client.close()


@pytest.mark.parametrize("usage", [{}, {"prompt_tokens": 500}, {"completion_tokens": 5}])
def test_unmeasured_turn_blocks_further_calls(usage):
    send = Mock(return_value=httpx.Response(200, json={"choices": [], "usage": usage}))
    policy = _policy(send, max_usd_budget=1)
    for _ in range(2):
        with pytest.raises(TechnicalAbort, match="usd_budget_cost_unknown"):
            policy.act(_obs())
    assert send.call_count == 1 and policy.cost_summary()["cost_unverified"]
    policy.client.close()


def test_record_cost_before_cancellation():
    control = runner.RunControl()

    def send(request):
        control.cancel()
        return httpx.Response(200, json={"usage": {"cost": 0.25}})

    policy = _policy(send, max_usd_budget=1)
    policy.checkpoint = control.checkpoint
    with pytest.raises(KeyboardInterrupt, match="operator_cancelled"):
        policy.act(_obs())
    assert policy.cost_summary()["budget_spent_usd"] == 0.25
    policy.client.close()


def test_provider_secrets_are_bound_to_the_intended_endpoint(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-openai")
    monkeypatch.delenv("OPENOCTO_COMPAT_API_KEY", raising=False)
    monkeypatch.delenv("OPENOCTO_VLA_API_KEY", raising=False)
    for provider in ("openai-compat", "vla-http"):
        assert provider_api_key(provider) is None
        assert provider_api_key(provider, "OPENAI_API_KEY") is None
    monkeypatch.setenv("OPENOCTO_COMPAT_API_KEY", "offline-compat")
    monkeypatch.setenv("OPENOCTO_API_BASE_URL", "https://trusted.invalid/v1/")
    assert provider_api_key("openai-compat", endpoint="https://trusted.invalid/v1") == "offline-compat"
    assert provider_api_key("openai-compat", endpoint="https://other.invalid/v1") is None
    assert provider_api_key("openai-compat", "OPENAI_API_KEY", endpoint="https://trusted.invalid/v1") is None
    for provider in ("openai", "openai-chat", "gemini", "anthropic", "openrouter"):
        with pytest.raises(ConfigError, match="custom API endpoint"):
            UniversalModelClient(provider=provider, model="unused", api_base_url="https://other.invalid")
    config = Settings(provider="openai-compat", model="qwen3-vl", allow_paid_api=False)
    for host in ("localhost", "127.0.0.1", "[::1]"):
        config.api_base_url = f"http://{host}:8000/v1"
        assert runner.preflight(config) is None
    for host in ("localhost.example", "127.0.0.1.example"):
        config.api_base_url = f"http://{host}/v1"
        assert runner.preflight(config) == "paid_api_not_authorized"
    config.api_base_url = "http://localhost@other.invalid/v1"
    assert runner.preflight(config) == "invalid_provider_endpoint"


def test_unknown_pricing_stays_unknown_in_mixed_estimates():
    models = (suite.ModelSpec(model="unknown-xyz"), suite.ModelSpec(model="gpt-5.4"))
    config = suite.SuiteConfig(models=models, max_usd_budget=1)
    result = suite.estimate_suite(config)
    assert result["estimated_total_usd"] is None and not result["pricing_known"]
    assert runner.preflight(Settings(model="unknown-xyz", max_usd_budget=1)) == "usd_budget_pricing_unknown"
    with pytest.raises(ValueError):
        suite.build_trial_matrix(replace(config, perturbation_override=("physics_drift",)))


@pytest.mark.parametrize(("options", "source"), [
    ({}, "openai-responses-api"),
    ({"max_usd_budget": 1}, "openai-chat-api"),
    ({"scenario_id": "lab006"}, "openai-chat-api"),
    ({"multiview": True}, "openai-chat-api"),
    ({"provider": "anthropic", "model": "claude-sonnet-4-6"}, "anthropic-api"),
])
def test_record_actual_benchmark_route_in_preflight(tmp_path, options, source):
    result = runner.run_episode(Settings(output_dir=tmp_path, mode="benchmark", allow_paid_api=False, **options))
    assert result["status"] == "blocked" and result["decision_source"] == source
    assert result["benchmark_eligible"] == (source == "openai-responses-api")


def test_benchmark_shares_one_allowance_across_all_seeds(monkeypatch, tmp_path):
    calls = []

    def run(settings, **kwargs):
        calls.append(settings.max_usd_budget)
        return {"status": "success", "run_dir": str(settings.seed), "api_cost_usd": 0.5}

    aggregate = Mock(return_value={})
    monkeypatch.setattr(runner, "run_episode", run)
    monkeypatch.setattr(runner, "aggregate_runs", aggregate)
    runner.run_benchmark(Settings(output_dir=tmp_path, mode="benchmark", max_usd_budget=1))
    assert calls == [1, 0.5]
    assert aggregate.call_args.kwargs["provider_batch"] is True


def _suite_config(tmp_path):
    return suite.SuiteConfig(output_dir=tmp_path, models=(suite.ModelSpec("gpt-5.4"),),
                             workers=2, max_usd_budget=1)


def _record(settings, status, cost, **metadata):
    recorder = RunRecorder(settings.output_dir, settings.public_dict())
    verdict = True if status == "success" else None
    result = {"status": status, "success": verdict, "mode": settings.mode,
              "scenario_id": settings.scenario_id, "seed": settings.seed, "model": settings.model,
              "perturbation_profile": settings.perturbation_profile,
              "privileged_evaluation": {"success": verdict}, "model_calls": 1, "api_cost_usd": cost, **metadata}
    return {**result, **recorder.finish(result)}


@pytest.mark.parametrize("status", ["blocked", "cancelled", "technical_abort"])
def test_unscored_trials_are_retried_on_resume(status, monkeypatch, tmp_path):
    def run(settings, control):
        control.cancel()
        return _record(settings, status, 0.0)

    monkeypatch.setattr(suite, "run_episode", run)
    config = _suite_config(tmp_path)
    first = suite.run_suite(config)
    second = suite.run_suite(replace(config, resume_dir=Path(first["suite_dir"])))
    assert first["completed_slots"] == second["completed_slots"] == 0
    assert second["attempted_slots"] == 2


def test_scope_custom_key_alias_on_cli_override(monkeypatch):
    monkeypatch.setenv("OPENOCTO_PROVIDER", "openai-compat")
    monkeypatch.setenv("OPENOCTO_API_BASE_URL", "https://trusted.invalid/v1")
    monkeypatch.setenv("OPENOCTO_API_KEY_ENV", "CUSTOM_SERVER_KEY")
    assert Settings.from_env().api_key_env == "CUSTOM_SERVER_KEY"
    switched = Settings.from_env(provider="anthropic", model="claude-sonnet-4-6")
    assert switched.api_key_env is None and switched.api_base_url is None
    monkeypatch.setenv("OPENOCTO_PROVIDER", "auto")
    monkeypatch.setenv("OPENOCTO_MODEL", "qwen3-vl")
    switched = Settings.from_env(model="gemini-2.5-pro")
    assert switched.api_key_env is None and switched.api_base_url is None


def test_scored_only_resume_and_budget_reconciliation(monkeypatch, tmp_path):
    calls = []

    def run(settings, control):
        calls.append((settings.scenario_id, settings.max_usd_budget))
        control.cancel()
        return _record(settings, "technical_abort" if len(calls) == 1 else "success", 0.5)

    monkeypatch.setattr(suite, "run_episode", run)
    config = _suite_config(tmp_path)
    first = suite.run_suite(config)
    assert first["completed_slots"] == 0 and first["workers"] == 1 and first["cancelled"]
    resumed = replace(config, resume_dir=Path(first["suite_dir"]))
    second = suite.run_suite(resumed)
    assert second["attempted_slots"] == 2 and second["completed_slots"] == 1
    assert second["spent_estimated_usd"] == 1 and second["budget_halted"]
    assert calls == [("lab002", 1), ("lab002", 0.5)]
    suite.run_suite(replace(resumed, max_usd_budget=None))
    assert len(calls) == 2
    with pytest.raises(ValueError, match="matrix"):
        suite.run_suite(replace(resumed, render_width=320))
    suite.run_suite(replace(resumed, max_usd_budget=2))
    assert calls[-1] == ("lab003", 1)


@pytest.mark.parametrize("partial", [None, 0.25])
def test_unknown_spend_stops_a_capped_suite_and_survives_resume(monkeypatch, tmp_path, partial):
    run = Mock(side_effect=lambda settings, **_: _record(
        settings, "technical_abort", None, cost_unverified=partial is not None, budget_spent_usd=partial,
    ))
    monkeypatch.setattr(suite, "run_episode", run)
    config = _suite_config(tmp_path)
    result = suite.run_suite(config)
    assert result["cost_unverified"] and result["budget_halted"] and result["completed_slots"] == 0
    resumed = suite.run_suite(replace(config, resume_dir=Path(result["suite_dir"])))
    assert resumed["spent_estimated_usd"] == (partial or 0)
    assert run.call_count == 1


def test_uncapped_parallel_cancellation_drains_started_trials(monkeypatch, tmp_path):
    control = runner.RunControl()
    barrier = Barrier(2, timeout=5)

    def worker(payload):
        barrier.wait()
        control.cancel()
        return _record(Settings.model_validate(payload), "success", 0.25)

    monkeypatch.setattr(suite, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(suite, "_run_slot_in_subprocess", worker)
    result = suite.run_suite(replace(_suite_config(tmp_path), max_usd_budget=None), control=control)
    assert result["cancelled"] and result["completed_slots"] == 2
    assert result["spent_estimated_usd"] == 0.5


def test_vla_authorization_credential_scope_and_sanitized_visual_notes(monkeypatch):
    settings = Settings(provider="vla-http", model="vla://other.invalid:9000", scenario_id="lab002")
    assert runner.preflight(settings) == "paid_api_not_authorized"
    with pytest.raises(ConfigError, match="authorization"):
        VLAHttpPolicy(settings, frame=lambda: None, plan=None)
    settings.allow_paid_api = True
    settings.max_usd_budget = 1
    assert runner.preflight(settings) == "usd_budget_pricing_unknown"
    monkeypatch.setenv("OPENOCTO_VLA_API_KEY", "offline-secret")
    monkeypatch.setenv("OPENOCTO_API_BASE_URL", "http://trusted.invalid:9000")
    settings.max_usd_budget = None
    transport = Mock(return_value=httpx.Response(200, json={
        "mode": "visual_skill", "operation": "finish", "explanation": "done offline-secret",
    }))
    policy = VLAHttpPolicy(settings, frame=lambda: None, plan=lambda *_: np.zeros((1, 4)),
                           transport=httpx.MockTransport(transport))
    policy.info = SimpleNamespace(action_space=SimpleNamespace(shape=(4,)), control_hz=200)
    policy.act(_obs())
    assert "Authorization" not in transport.call_args.args[0].headers
    assert policy.transcript()[0]["arguments"] == {"explanation": "done [REDACTED]"}
    policy.close()


def test_callback_and_control_step_capture_actual_public_input():
    recorder, on_rgbd = Mock(), Mock()
    sink = runner.ArtifactSink(recorder, None, None, 0, on_rgbd=on_rgbd)
    before = Observation(images=_obs().images, state={"eef_pos": np.ones(3), "private": np.ones(2)},
                         state_time=0.25, image_times={"rgb": 0.25})
    frame = SimpleNamespace(rgb=before.images["rgb"], depth=np.ones((24, 32)))
    sink.current_frame = lambda: frame
    after = Observation(images={}, state={"eef_pos": np.zeros(3)}, state_time=0.255)
    sink.log_step(50, before, SimpleNamespace(data=np.zeros(4), meta={}), SimpleNamespace(observation=after))
    on_rgbd.assert_called_once_with(frame, 0.25)
    key, note = recorder.event.call_args.args
    assert key == "control_step" and note["state_time_before"] == 0.25
    assert note["robot_before"] == {"eef_pos": [1, 1, 1]}


def test_rejected_url_credentials_never_reach_run_artifacts(tmp_path):
    settings = Settings(output_dir=tmp_path, provider="openai-compat",
                        api_base_url="https://user:do-not-record@example.invalid/v1")
    result = runner.run_episode(settings)
    assert result["termination_reason"] == "invalid_provider_endpoint"
    for artifact in Path(result["run_dir"]).glob("*.*"):
        assert b"do-not-record" not in artifact.read_bytes()
