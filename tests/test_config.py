import pytest
from pydantic import ValidationError
from openocto.config import BENCHMARK_INSTRUCTION, BENCHMARK_SEEDS, Settings


def test_benchmark_is_fixed_and_sandbox_exploratory():
    assert BENCHMARK_SEEDS == tuple(range(1000, 1010))
    assert Settings(mode="benchmark").instruction == BENCHMARK_INSTRUCTION
    with pytest.raises(ValidationError):
        Settings(mode="benchmark", instruction="Move anything")
    with pytest.raises(ValidationError):
        Settings(mode="benchmark", seed=1010)
    assert Settings(mode="sandbox", seed=8, instruction="Observe the bench").mode == "sandbox"


def test_env_whitelist_and_credentials_never_serialized(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-credential-canary")
    monkeypatch.setenv("OPENOCTO_MODEL", "configured-model")
    monkeypatch.setenv("OPENOCTO_ALLOW_PAID_API", "false")
    config = Settings.from_env()
    assert config.model == "configured-model"
    assert config.allow_paid_api is False
    assert "unit-test-credential-canary" not in config.model_dump_json()
    assert "OPENAI_API_KEY" not in str(config.public_dict())


def test_step_budget_is_positive():
    with pytest.raises(ValidationError):
        Settings(control_step_budget=0)


def test_scenario_defaults_resolve_independently_and_keep_lab001_protocol():
    from openocto.scenarios import get_scenario

    first = Settings(mode="benchmark", scenario_id="lab001")
    second = Settings(mode="benchmark", scenario_id="lab002")
    assert first.seed == 1000
    assert first.instruction == BENCHMARK_INSTRUCTION
    assert first.control_step_budget == 20000
    assert first.physics_dt == .005
    assert get_scenario(first.scenario_id).benchmark_seeds == BENCHMARK_SEEDS
    assert second.seed == 2000
    assert second.instruction == get_scenario("lab002").instruction
    assert second.instruction != first.instruction
    assert second.control_step_budget == 12000
    assert get_scenario("lab002").benchmark_seeds == (2000, 2001, 2002)
    for scenario, bad_seed in (("lab001", 2000), ("lab002", 1000)):
        with pytest.raises(ValidationError):
            Settings(mode="benchmark", scenario_id=scenario, seed=bad_seed)


def test_unknown_scenario_rejected_before_execution():
    with pytest.raises(ValidationError):
        Settings(scenario_id="UNKNOWN-SCENARIO")


def test_scenario_defaults_do_not_override_explicit_diagnostic_limits():
    settings = Settings(scenario_id="lab002", mode="engineering", seed=2002,
                        control_step_budget=7, physics_dt=.002)
    assert settings.seed == 2002
    assert settings.control_step_budget == 7
    assert settings.physics_dt == .002
