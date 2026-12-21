"""Real MuJoCo stepping behind the public Inspect Robots Embodiment contract."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np
from inspect_robots import Action, ActionSemantics, Box, CameraSpec, EmbodimentBase, EmbodimentInfo, Observation, ObservationSpace, StepResult
from inspect_robots.errors import SafetyAbort

from openocto.agents.contracts import PUBLIC_FEEDBACK
from openocto.config import Settings
from openocto.scenarios import get_scenario
from openocto.worlds.panda import PhysicsSafetyError


class MujocoEmbodiment(EmbodimentBase):
    def __init__(self, settings: Settings, *, checkpoint: Callable[[], None] = lambda: None, on_capture: Callable | None = None, world: Any | None = None, scenario=None):
        self.settings = settings
        self.checkpoint = checkpoint
        self.scenario = scenario or get_scenario(settings.scenario_id)
        self.world = world if world is not None else self.scenario.create_world(settings)
        self.initialization_steps = int(getattr(self.world, "initialization_steps", 0))
        self.on_capture = on_capture
        self.frame_interval = max(1, round(0.1 / settings.physics_dt))
        self.frame = None
        self.instruction = ""
        self.feedback: dict = {}
        self.steps = 0
        self.seed = settings.seed
        self.latest_evaluation: dict = {}
        self.viewer = None
        self.info = EmbodimentInfo(
            name=f"openocto/mujoco-panda-{self.scenario.id}",
            action_space=Box((4,), low=np.asarray(self.world.action_low), high=np.asarray(self.world.action_high), semantics=ActionSemantics("eef_abs_pose", gripper="continuous", frame="world", dim_labels=("x", "y", "z", "gripper_open"))),
            observation_space=ObservationSpace(cameras=(CameraSpec("rgb", settings.render_height, settings.render_width),), state_keys=frozenset({"eef_pos", "joint_pos", "gripper"})),
            control_hz=1 / settings.physics_dt,
            is_simulated=True,
            capabilities=frozenset({"seedable", "resettable", "auto_reset", "privileged_success", "renderable"}),
            environment_id=f"mujoco-{mujoco.__version__}", environment_revision=self.scenario.revision,
            docs="Downward gripper orientation; Cartesian setpoints in metres in world coordinates, gripper opening 0..1. One action is exactly one MuJoCo timestep.",
        )

    def _observation(self, *, capture: bool) -> Observation:
        status = self.world.public_status()
        images = {}
        times = {}
        if capture:
            self.frame = self.world.observe_rgbd()
            images = {"rgb": self.frame.rgb}
            times = {"rgb": float(status["sim_time"])}
            if getattr(self.settings, "multiview", False) and hasattr(self.world, "observe_camera"):
                for cam_name in getattr(self.world, "extra_cameras", ()):
                    if mujoco.mj_name2id(self.world.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name) >= 0:
                        images[cam_name] = self.world.observe_camera(cam_name)
                        times[cam_name] = float(status["sim_time"])
        result = Observation(images=images, state={key: np.asarray(status[key], dtype=np.float64) for key in ("eef_pos", "joint_pos", "gripper")}, instruction=self.instruction, image_times=times, state_time=float(status["sim_time"]), extra={"feedback": dict(self.feedback), "control_steps": self.steps})
        if capture and self.on_capture:
            self.on_capture(result)
        return result

    def reset(self, scene, *, seed=None) -> Observation:
        self.checkpoint()
        # Core also records its derived rollout seed. The scenario's explicit
        # layout seed remains exactly scene.init_seed.
        self.seed = scene.init_seed if scene.init_seed is not None else (seed if seed is not None else self.settings.seed)
        self.world.reset(self.seed)
        self.initialization_steps += int(getattr(self.world, "initialization_steps", 0))
        self.instruction = scene.instruction
        self.steps = 0
        self.feedback = {}
        self.latest_evaluation = {}
        if self.settings.viewer and self.viewer is None:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.world.model, self.world.data)
        return self._observation(capture=True)

    def plan(self, operation: str, position) -> np.ndarray:
        return self.world.plan_skill(operation, position)

    def current_frame(self):
        if self.frame is None:
            raise RuntimeError("Camera has not been initialized")
        return self.frame

    def step(self, action: Action) -> StepResult:
        self.checkpoint()
        data = np.asarray(action.data, dtype=np.float64)
        if data.shape != (4,) or not np.isfinite(data).all():
            raise ValueError("Invalid finite 4D Cartesian control action")
        try:
            self.world.step(data)
        except PhysicsSafetyError:
            raise SafetyAbort("physical_safety_constraint_violation") from None
        finally:
            # A post-integration safety fault still consumed a real mj_step.
            self.steps = int(self.world.control_steps)
        end = bool(action.meta.get("skill_end"))
        operation = str(action.meta.get("operation", "unknown"))
        if end:
            result = self.world.skill_result(operation)
            self.feedback = {key: result[key] for key in PUBLIC_FEEDBACK if key in result}
            self.feedback["operation"] = operation
        capture = end or self.steps % self.frame_interval == 0
        observation = self._observation(capture=capture)
        if self.viewer is not None and self.steps % 4 == 0:
            self.viewer.sync()
        # Privileged evaluation is held outside observations and model tools.
        self.latest_evaluation = self.scenario.evaluate(self)
        scoring_enabled = self.settings.mode != "sandbox" and (self.settings.mode != "assistant" or self.settings.instruction == self.scenario.instruction)
        success = end and bool(self.latest_evaluation.get("success")) and scoring_enabled
        finished = bool(action.meta.get("openocto_finish"))
        return StepResult(observation, terminated=success or finished, termination_reason="independent_success" if success else ("agent_finished" if finished else None), info={"evaluation": self.latest_evaluation} if end else {})

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
        self.world.close()
