"""Interface fixtures prove extension points, never physical/model evidence."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from inspect_robots import (ActionSemantics, Box, CameraSpec, EmbodimentBase,
                           EmbodimentInfo, Observation, ObservationSpace,
                           Scene, StepResult, Target)
from inspect_robots_agent import AssistantMessage

from openocto.agents.contracts import Capability
from openocto.agents.gpt import VisualPolicy
from openocto.config import Settings
from openocto.evaluation.runner import RunControl, run_benchmark, run_episode
from openocto.perception import CameraCalibration, RGBDFrame
from openocto.reporting import verify_run
from openocto.scenarios import ScenarioSpec, get_scenario, list_scenarios, register_scenario


PRIVATE_SENTINEL = "FIXTURE_EVALUATOR_ONLY_7491"


class InterfaceFixtureBody(EmbodimentBase):
    """A two-dimensional counter, explicitly not a physical world."""

    fail_after_step = False

    def __init__(self, settings, *, scenario, checkpoint, on_capture):
        self.settings, self.scenario = settings, scenario
        self.checkpoint, self.on_capture = checkpoint, on_capture
        self.steps = self.initialization_steps = 0
        self.finished = self.closed = False
        self.seed = None
        self.instruction = ""
        self.frame = RGBDFrame(
            np.zeros((24, 32, 3), dtype=np.uint8), np.ones((24, 32)),
            CameraCalibration(32, 24, 30, 30, 15.5, 11.5, np.eye(4)),
        )
        self.info = EmbodimentInfo(
            name="TEST-ONLY / interface fixture / NOT PHYSICAL",
            action_space=Box((2,), low=np.zeros(2), high=np.ones(2),
                             semantics=ActionSemantics("joint_pos")),
            observation_space=ObservationSpace(
                cameras=(CameraSpec("rgb", 24, 32),), state_keys=frozenset({"joint_pos"})),
            control_hz=1 / settings.physics_dt,
            is_simulated=True,
            capabilities=frozenset({"seedable", "resettable", "auto_reset", "privileged_success"}),
            environment_id="nonphysical-interface-fixture",
            environment_revision=scenario.revision,
        )

    def _observation(self):
        stamp = self.steps * self.settings.physics_dt
        return Observation(
            images={"rgb": self.frame.rgb}, image_times={"rgb": stamp},
            state={"joint_pos": np.zeros(2), "hidden_object_pose": np.array([999.])},
            instruction=self.instruction, state_time=stamp,
            extra={"control_steps": self.steps, "privileged_evaluation": PRIVATE_SENTINEL,
                   "feedback": {"code": "fixture", "success": True, "identity": PRIVATE_SENTINEL}},
        )

    def reset(self, scene, *, seed=None):
        self.checkpoint()
        self.seed = scene.init_seed
        self.instruction = scene.instruction
        self.steps = 0
        self.finished = False
        observation = self._observation()
        if self.on_capture:
            self.on_capture(observation)
        return observation

    def current_frame(self):
        return self.frame

    def plan(self, operation, position=None):
        assert operation in {"tick", "finish"}
        assert position is None
        return np.array([[.25, .5]])

    def step(self, action):
        self.checkpoint()
        assert action.data.shape == (2,)
        self.steps += 1
        if self.fail_after_step:
            raise RuntimeError("Injected interface-fixture execution error")
        self.finished = bool(action.meta.get("openocto_finish"))
        return StepResult(self._observation(), terminated=self.finished,
                          termination_reason="agent_finished" if self.finished else None)

    def close(self):
        self.closed = True


@pytest.fixture
def fixture_scenario(monkeypatch):
    import openocto.scenarios as registry

    list_scenarios()  # Load builtins before isolating this test's registrations.
    monkeypatch.setattr(registry, "_SCENARIOS", dict(registry._SCENARIOS))
    created = []

    def construct(settings, **kwargs):
        body = InterfaceFixtureBody(settings, **kwargs)
        created.append(body)
        return body

    def unused_world(*args, **kwargs):
        raise AssertionError("The generic runner must use the registered embodiment factory")

    spec = ScenarioSpec(
        id="fixture003", revision="fixture-v1", name="TEST-ONLY interface fixture",
        description="Nonphysical test of third-scenario registration and execution.",
        instruction="Advance twice and request independent fixture evaluation.",
        benchmark_seeds=(7001, 7002), control_step_budget=3, physics_dt=.005,
        robot="nonphysical-test-counter", backend="test-fixture",
        scoring_version="fixture-independent-v1",
        score_description="Fixture counter must reach three and terminate; not physical evidence.",
        capabilities=(
            Capability("fixture_tick", "tick", "Advance the fixture counter by one."),
            Capability("fixture_finish", "finish", "Request the independent fixture check.", terminal=True),
        ),
        world_factory=unused_world, embodiment_factory=construct,
        evaluator=lambda body: {"success": body.steps >= 3 and body.finished,
                                "scoring_version": "fixture-independent-v1",
                                "fixture_secret": PRIVATE_SENTINEL},
        physics_configuration_factory=lambda body: {
            "world": {"kind": "nonphysical-interface-fixture", "variant": getattr(body, "physics_variant", 0)},
            "controller": {"dimension": 2, "range": [0, 1]},
            "scorer": {"minimum_counter": 3},
            "implementation": {"fixture": "nonphysical-contract-test"},
            "runtime": {"backend": "test-fixture"},
        },
        policy_guidance="Use the advertised fixture controls; this is not a robot experiment.",
        safety_constraints=("Actions stay inside the declared two-dimensional box.",),
        requirements=("Test fixture only; no simulator or rendering hardware.",),
    )
    register_scenario(spec)
    return spec, created


def test_discovery_rejects_unknown_duplicate_and_mutated_definitions():
    assert {"lab001", "lab002"} <= {scenario.id for scenario in list_scenarios()}
    first = get_scenario("lab001")
    assert first.scoring_version == "lab001-stability-v2"
    with pytest.raises(ValueError, match="already registered"):
        register_scenario(first)
    with pytest.raises(ValueError, match="Unknown scenario"):
        get_scenario("not-registered")
    with pytest.raises(FrozenInstanceError):
        first.revision = "changed"
    with pytest.raises(ValueError):
        replace(first, benchmark_seeds=(1000, 1000))
    with pytest.raises(ValueError):
        replace(first, capabilities=(Capability("first", "second", "A"),
                                     Capability("second", "third", "B")))


def test_public_scenario_metadata_never_serializes_factories_or_evaluator(fixture_scenario):
    spec, _ = fixture_scenario
    public = spec.public_dict()
    assert public["id"] == spec.id
    assert public["benchmark_seeds"] == [7001, 7002]
    assert "evaluator" not in public
    assert "world_factory" not in public
    assert "embodiment_factory" not in public
    assert PRIVATE_SENTINEL not in json.dumps(public)


@pytest.mark.parametrize("commands,expected,steps", [
    (["fixture_tick", "fixture_tick", "fixture_finish"], "success", 3),
    (["fixture_finish"], "task_failure", 1),
    (["fixture_tick"] * 3, "budget_exhausted", 3),
])
def test_third_scenario_uses_common_runner_policy_and_independent_verdict(
    tmp_path, fixture_scenario, commands, expected, steps,
):
    spec, created = fixture_scenario
    control, snapshots = RunControl(), []
    remaining = iter(commands)

    def callback(kind, payload):
        if kind == "status" and payload.get("state") == "waiting_for_operator":
            snapshot = control.bridge_observation()
            snapshots.append(snapshot)
            control.submit_action({"request_id": snapshot["request_id"],
                                   "operation": next(remaining),
                                   "explanation": "Automated nonphysical interface fixture; not model evidence."})

    result = run_episode(Settings(scenario_id=spec.id, mode="assistant", output_dir=tmp_path),
                         control=control, on_event=callback)
    assert result["status"] == expected, result
    assert result["success"] is (expected == "success")
    assert result["control_steps"] == result["external_decisions"] == steps
    assert result["simulated_seconds"] == pytest.approx(steps * .005)
    assert result["scenario_id"] == spec.id
    assert result["scenario_revision"] == spec.revision
    assert result["backend"] == "test-fixture"
    assert result["model_calls"] == result["http_requests"] == 0
    assert result["live_model"] is False
    assert result["privileged_evaluation"]["fixture_secret"] == PRIVATE_SENTINEL
    assert PRIVATE_SENTINEL not in json.dumps(snapshots)
    assert "hidden_object_pose" not in json.dumps(snapshots)
    assert len(created) == 1 and created[0].closed and created[0].seed == 7001
    assert verify_run(result["run_dir"])["valid"]
    config = json.loads((Path(result["run_dir"]) / "config.json").read_text())
    assert config["scenario_id"] == spec.id
    assert config["scenario_revision"] == spec.revision
    assert config["physics_fingerprint"] == result["physics_fingerprint"]
    assert result["physics_configuration_unchanged"] is True
    assert result["physics_fingerprint_final_sha256"] == result["physics_fingerprint"]["sha256"]
    assert "physics_fingerprint" not in json.dumps(snapshots)


def test_runtime_configuration_drift_is_a_technical_abort(tmp_path, fixture_scenario, monkeypatch):
    spec, _ = fixture_scenario
    original = InterfaceFixtureBody.step

    def altered_step(self, action):
        result = original(self, action)
        self.physics_variant = 1
        return result

    monkeypatch.setattr(InterfaceFixtureBody, "step", altered_step)
    control = RunControl()

    def callback(kind, payload):
        if kind == "status" and payload.get("state") == "waiting_for_operator":
            control.submit_action({"request_id": payload["request_id"], "operation": "fixture_finish",
                                   "explanation": "Nonphysical configuration-drift regression."})

    result = run_episode(Settings(scenario_id=spec.id, mode="assistant", output_dir=tmp_path),
                         control=control, on_event=callback)
    assert result["status"] == "technical_abort" and result["success"] is None
    assert result["control_steps"] == 1
    assert result["physics_configuration_unchanged"] is False
    assert result["physics_fingerprint_final_sha256"] != result["physics_fingerprint"]["sha256"]
    assert verify_run(result["run_dir"])["valid"]


def test_third_scenario_technical_error_and_cancellation_remain_distinct(
    tmp_path, fixture_scenario, monkeypatch,
):
    spec, _ = fixture_scenario
    monkeypatch.setattr(InterfaceFixtureBody, "fail_after_step", True)
    control = RunControl()

    def callback(kind, payload):
        if kind == "status" and payload.get("state") == "waiting_for_operator":
            control.submit_action({"request_id": payload["request_id"], "operation": "fixture_tick",
                                   "explanation": "Inject a nonphysical interface failure."})

    settings = Settings(scenario_id=spec.id, mode="assistant", output_dir=tmp_path)
    failed = run_episode(settings, control=control, on_event=callback)
    assert failed["status"] == "technical_abort" and failed["success"] is None
    assert failed["control_steps"] == 1
    assert verify_run(failed["run_dir"])["valid"]
    cancelled_control = RunControl()
    cancelled_control.cancel()
    cancelled = run_episode(settings, control=cancelled_control)
    assert cancelled["status"] == "cancelled" and cancelled["success"] is None
    assert cancelled["control_steps"] == 0


def test_third_scenario_benchmark_uses_its_seed_protocol_without_api_calls(tmp_path, fixture_scenario):
    spec, _ = fixture_scenario
    summary = run_benchmark(Settings(scenario_id=spec.id, mode="benchmark", output_dir=tmp_path))
    records = [json.loads(path.read_text()) for path in Path(summary["run_dir"]).glob("trials/*/result.json")]
    assert sorted(record["seed"] for record in records) == [7001, 7002]
    assert all(record["scenario_id"] == spec.id for record in records)
    assert all(record["status"] == "blocked" and record["model_calls"] == 0 for record in records)
    assert summary["scored_trials"] == 0


def test_generic_api_policy_accepts_new_tools_and_bound_action_dimension(fixture_scenario):
    spec, _ = fixture_scenario
    settings = Settings(scenario_id=spec.id)
    body = InterfaceFixtureBody(settings, scenario=spec, checkpoint=lambda: None, on_capture=None)
    observation = body.reset(Scene("fixture", spec.instruction, init_seed=7001))
    prompts, schemas = [], []
    names = iter(("pick", "fixture_tick"))

    class WireFixture:
        def complete(self, history, tools):
            prompts.append(json.dumps(history))
            schemas.append(tools)
            name = next(names)
            return AssistantMessage(None, (SimpleNamespace(
                id=f"fixture-{len(prompts)}", name=name,
                arguments=json.dumps({"explanation": "Offline interface fixture."}), extra_content=None),))

    policy = VisualPolicy(settings, frame=body.current_frame, plan=body.plan,
                          capabilities=spec.capabilities, policy_guidance=spec.policy_guidance, client=WireFixture())
    policy.bind(body.info)
    policy.reset(Scene("fixture", spec.instruction,
                       target=Target("private", {"secret": PRIVATE_SENTINEL}),
                       metadata={"private": PRIVATE_SENTINEL}))
    chunk = policy.act(observation)
    assert len(prompts) == 2  # Unsupported legacy pick was rejected without motion.
    assert chunk.actions[0].data.shape == (2,)
    assert chunk.actions[0].meta["operation"] == "tick"
    assert {tool["function"]["name"] for tool in schemas[-1]} == {"fixture_tick", "fixture_finish"}
    public_prompt = " ".join(prompts) + json.dumps(schemas)
    assert PRIVATE_SENTINEL not in public_prompt
    assert "visible vial" not in public_prompt and "receiving tray" not in public_prompt


def test_published_v01_result_is_preserved_byte_for_byte():
    historical = Path(__file__).resolve().parents[1] / "docs/results/astra-20261028.json"
    assert hashlib.sha256(historical.read_bytes()).hexdigest() == (
        "1fc4b37f15153ef8f4dd25fb7dff1aa7b6f943fa5fe890f3fb0308c961e0d51c"
    )
