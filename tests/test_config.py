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
