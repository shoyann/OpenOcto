"""Resolved, serializable configuration; credentials never enter this object."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from openocto.scenarios import DEFAULT_SCENARIO_ID, get_scenario

# Compatibility aliases for V0.1 callers. New execution uses the selected spec.
BENCHMARK_SEEDS = get_scenario().benchmark_seeds
BENCHMARK_INSTRUCTION = get_scenario().instruction


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    scenario_id: str = DEFAULT_SCENARIO_ID
    model: str = Field(default="gpt-6.1-sol", min_length=1, max_length=160)
    reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = "low"
    external_operator_model: str | None = Field(default=None, max_length=160)
    mode: Literal["benchmark", "sandbox", "engineering", "assistant"] = "sandbox"
    seed: int = Field(default=1000, ge=0, le=2**32 - 1)
    instruction: str = Field(default=BENCHMARK_INSTRUCTION, min_length=1, max_length=12000)
    control_step_budget: int = Field(default=20000, ge=1, le=1000000)
    max_model_calls: int = Field(default=80, ge=1, le=1000)
    max_no_progress_calls: int = Field(default=12, ge=1, le=1000)
    api_timeout_seconds: float = Field(default=60.0, ge=1, le=600)
    max_output_tokens: int = Field(default=4096, ge=128, le=16000)
    output_dir: Path = Path("runs")
    render_width: int = Field(default=640, ge=160, le=1280)
    render_height: int = Field(default=480, ge=120, le=960)
    physics_dt: float = Field(default=0.005, ge=0.001, le=0.005)
    allow_paid_api: bool = False
    viewer: bool = False
    label: str = Field(default="", max_length=160)

    @model_validator(mode="before")
    @classmethod
    def scenario_defaults(cls, values):
        if not isinstance(values, dict):
            return values
        values = dict(values)
        spec = get_scenario(values.get("scenario_id", DEFAULT_SCENARIO_ID))
        for key, default in (("seed", spec.benchmark_seeds[0]), ("instruction", spec.instruction),
                             ("control_step_budget", spec.control_step_budget), ("physics_dt", spec.physics_dt)):
            if values.get(key) is None:
                values[key] = default
        return values

    @model_validator(mode="after")
    def fixed_benchmark(self) -> Settings:
        spec = get_scenario(self.scenario_id)
        if self.mode == "benchmark":
            if self.instruction != spec.instruction:
                raise ValueError("Benchmark instruction is fixed; use sandbox for edited tasks")
            if self.seed not in spec.benchmark_seeds:
                raise ValueError(f"Benchmark seeds for {spec.id} are {spec.benchmark_seeds}")
        return self

    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        from openocto.scenarios.plugins import environment_plugin_selectors, load_scenario_plugins
        load_scenario_plugins(environment_plugin_selectors())
        values: dict[str, object] = {}
        mapping = {
            "OPENOCTO_SCENARIO": "scenario_id",
            "OPENOCTO_MODEL": "model", "OPENOCTO_OUTPUT_DIR": "output_dir",
            "OPENOCTO_REASONING_EFFORT": "reasoning_effort",
            "OPENOCTO_CONTROL_STEP_BUDGET": "control_step_budget",
            "OPENOCTO_API_TIMEOUT_SECONDS": "api_timeout_seconds",
            "OPENOCTO_MAX_MODEL_CALLS": "max_model_calls",
            "OPENOCTO_MAX_OUTPUT_TOKENS": "max_output_tokens",
            "OPENOCTO_ALLOW_PAID_API": "allow_paid_api",
            "OPENOCTO_VIEWER": "viewer",
        }
        for variable, field in mapping.items():
            if variable in os.environ:
                values[field] = os.environ[variable]
        values.update(overrides)
        return cls.model_validate(values)

    def public_dict(self) -> dict:
        return self.model_dump(mode="json")
