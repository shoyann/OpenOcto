"""Scenario composition around Inspect Robots, without a second run lifecycle."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from openocto.agents.contracts import Capability


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    revision: str
    name: str
    description: str
    instruction: str
    benchmark_seeds: tuple[int, ...]
    control_step_budget: int
    robot: str
    backend: str
    scoring_version: str
    score_description: str
    capabilities: tuple[Capability, ...]
    world_factory: Callable[..., Any]
    embodiment_factory: Callable[..., Any]
    evaluator: Callable[[Any], dict]
    engineering_policy_factory: Callable[..., Any] | None = None
    physics_configuration_factory: Callable[[Any], dict] | None = None
    physics_dt: float = 0.005
    policy_guidance: str = ""
    safety_constraints: tuple[str, ...] = ()
    requirements: tuple[str, ...] = ()
    contract_version: int = 1
    implementation_dependencies: tuple[str, ...] = ()
    asset_dependencies: tuple[str, ...] = ()
    perturbation_profiles: tuple[str, ...] = ("nominal",)
    scene_taxonomy: tuple[str, str] | None = None

    def __post_init__(self):
        import re
        if not re.fullmatch(r"[a-z][a-z0-9_-]+", self.id):
            raise ValueError("Scenario IDs must be lowercase stable identifiers")
        if not all((self.revision, self.instruction, self.scoring_version, self.name)):
            raise ValueError("Scenario identity, instruction and scoring version are required")
        if not all(callable(fn) for fn in (self.world_factory, self.embodiment_factory, self.evaluator)):
            raise ValueError("Scenario construction and evaluation hooks must be callable")
        if self.engineering_policy_factory is not None and not callable(self.engineering_policy_factory):
            raise ValueError("Engineering diagnostic factory must be callable")
        if self.physics_configuration_factory is not None and not callable(self.physics_configuration_factory):
            raise ValueError("Physics configuration factory must be callable")
        if not self.benchmark_seeds or len(set(self.benchmark_seeds)) != len(self.benchmark_seeds):
            raise ValueError("A scenario needs a nonempty unique seed protocol")
        if any(not isinstance(s, int) or isinstance(s, bool) or not 0 <= s <= 2**32 - 1 for s in self.benchmark_seeds):
            raise ValueError("Scenario seeds must be valid unsigned integers")
        if self.control_step_budget < 1 or not 0.001 <= self.physics_dt <= 0.005:
            raise ValueError("Invalid scenario budget or timestep")
        if not self.capabilities or len({c.name for c in self.capabilities}) != len(self.capabilities):
            raise ValueError("Scenario capability names must be nonempty and unique")
        if len({c.operation for c in self.capabilities}) != len(self.capabilities):
            raise ValueError("Scenario skill operations must be unique")
        aliases = {}
        for capability in self.capabilities:
            for alias in {capability.name, capability.operation}:
                if alias in aliases:
                    raise ValueError("Scenario capability aliases must not overlap")
                aliases[alias] = capability

    def validate_perturbation(self, profile: str) -> None:
        if profile not in self.perturbation_profiles:
            raise ValueError(f"Scenario {self.id} does not support perturbation {profile!r}")

    def create_world(self, settings, *, render=True):
        self.validate_perturbation(getattr(settings, "perturbation_profile", "nominal"))
        return self.world_factory(settings, render=render)

    def create_embodiment(self, settings, *, checkpoint, on_capture):
        return self.embodiment_factory(settings, scenario=self, checkpoint=checkpoint, on_capture=on_capture)

    def evaluate(self, embodiment) -> dict:
        return self.evaluator(embodiment)

    def capture_physics_fingerprint(self, embodiment) -> dict:
        """Capture the loaded physical configuration, never policy observations."""
        from openocto.physics_fingerprint import make_physics_fingerprint
        if self.physics_configuration_factory is None:
            raise ValueError(f"Scenario {self.id} must provide a physics configuration snapshot")
        configuration = self.physics_configuration_factory(embodiment)
        from .plugins import external_physics_dependencies
        dependencies = external_physics_dependencies(self, embodiment)
        if dependencies is not None:
            configuration = {**configuration, "implementation": {
                **configuration.get("implementation", {}), "external_dependencies": dependencies,
            }}
            # External module names can contain words such as "secrets". Keep
            # names as values so ordinary artifact credential redaction does not
            # mistake namespaced physical constants for credential fields.
            for component in ("controller", "scorer"):
                section = configuration.get(component, {})
                constants = section.get("constants") if isinstance(section, dict) else None
                if isinstance(constants, dict):
                    configuration[component] = {**section, "constants": [
                        {"name": name, "value": constants[name]} for name in sorted(constants)
                    ]}
        world = getattr(embodiment, "world", None)
        profile = getattr(world, "perturbation_profile", "nominal")
        if profile != "nominal" and "perturbation" in configuration["world"]:
            # Compare robustness cohorts by the same unperturbed model plus
            # sampling policy. The primary digest still seals the exact sample.
            from dataclasses import asdict
            from openocto.physics_fingerprint import semantic_implementation_digest
            from openocto.worlds.perturbations import get_perturbation_spec

            if not hasattr(world, "_nominal_model_sha256"):
                import hashlib
                import mujoco
                import numpy as np

                settings = embodiment.settings.model_copy(update={"perturbation_profile": "nominal"})
                with self.create_world(settings, render=False) as base:
                    buffer = np.empty(mujoco.mj_sizeModel(base.model), dtype=np.uint8)
                    mujoco.mj_saveModel(base.model, buffer=buffer)
                    world._nominal_model_sha256 = hashlib.sha256(buffer).hexdigest()
            policy = asdict(get_perturbation_spec(profile))
            policy.pop("description")
            configuration["world"]["perturbation_family_sha256"] = semantic_implementation_digest(
                self.id, self.revision, self.scoring_version, world._nominal_model_sha256, policy,
                {k: v for k, v in configuration.items() if k != "world"},
            )
        return make_physics_fingerprint({
            **configuration,
            "scenario": {"id": self.id, "revision": self.revision,
                         "scoring_version": self.scoring_version},
        })

    def create_engineering_policy(self, frame, plan, emit):
        if self.engineering_policy_factory is None:
            raise ValueError(f"Scenario {self.id} has no engineering diagnostic")
        return self.engineering_policy_factory(frame, plan, emit)

    def create_scorer(self, mode):
        from openocto.evaluation.scoring import ScenarioScorer
        return ScenarioScorer(mode, description=self.score_description, name=self.id,
                              scoring_version=self.scoring_version)

    def public_dict(self) -> dict:
        """Discovery metadata; never serialize factories or evaluator state."""
        return {
            "id": self.id, "revision": self.revision, "name": self.name,
            "contract_version": self.contract_version,
            "supported_modes": ["benchmark", "sandbox", "assistant"] + (
                ["engineering"] if self.engineering_policy_factory is not None else []),
            "description": self.description, "instruction": self.instruction,
            "benchmark_seeds": list(self.benchmark_seeds),
            "perturbation_profiles": list(self.perturbation_profiles),
            "control_step_budget": self.control_step_budget, "physics_dt": self.physics_dt,
            "robot": self.robot, "backend": self.backend, "scoring_version": self.scoring_version,
            "capabilities": [c.public_dict() for c in self.capabilities],
            "policy_guidance": self.policy_guidance,
            "safety_constraints": list(self.safety_constraints), "requirements": list(self.requirements),
        }

    def protocol(self, settings) -> dict:
        return {
            "protocol_revision": "openocto-scenario-v1",
            "scenario_id": self.id, "scenario_revision": self.revision,
            "scoring_version": self.scoring_version, "seeds": list(self.benchmark_seeds),
            "instruction": self.instruction,
            "control_step_budget": settings.control_step_budget,
            "physics_timestep_seconds": settings.physics_dt,
        }
