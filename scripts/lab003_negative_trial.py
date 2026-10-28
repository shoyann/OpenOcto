#!/usr/bin/env python3
"""Reproduce an intentionally incorrect LAB-003 trial through real RGB-D actions.

This engineering diagnostic swaps the destinations, not the simulator objects or
scoring rules. It makes no model API calls. Each invocation creates a new complete
run directory with video, native RRD, and the normal independent evaluation.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/lab003-intentional-negative"))
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("RERUN_ANALYTICS_ENABLED", "false")

    import numpy as np
    from inspect_robots import Action, ActionChunk, PolicyInfo
    from openocto.agents.lab003_engineering import RelationalEngineeringPolicy, visible_regions
    from openocto.config import Settings
    from openocto.evaluation.runner import run_episode
    from openocto.perception import ground_target
    from openocto.scenarios import get_scenario
    import openocto.scenarios as registry

    class SwappedPadReference(RelationalEngineeringPolicy):
        def bind(self, info):
            super().bind(info)
            self.info = PolicyInfo("openocto/intentional-wrong-assignment-RGBD-NOT-GPT",
                                   info.action_space, info.observation_space, info.control_hz)

        def act(self, observation):
            if self.index not in (1, 3):
                return super().act(observation)
            color = "yellow" if self.index == 1 else "blue"
            target = visible_regions(observation.images["rgb"], color)[0]
            position = ground_target(self.frame(), target).position
            note = {
                "policy": "INTENTIONALLY_INCORRECT_ENGINEERING_RGBD_NOT_GPT", "operation": "place",
                "reason": f"Negative trial: deliberately use the wrong {color} destination.",
                "target": target.model_dump(mode="json"),
            }
            self.notes.append(note)
            self.emit("tool_call", note)
            controls = self.plan("place", position)
            self.index += 1
            self.attempts += 1
            return ActionChunk([Action(np.asarray(row, dtype=float), {
                "operation": "place", "skill_end": i == len(controls) - 1,
            }) for i, row in enumerate(controls)], control_hz=self.info.control_hz)

    def wrong_reference(frame, plan, emit):
        return SwappedPadReference(frame, plan, emit)

    scenario = get_scenario("lab003")
    # Diagnostic-only substitution of the engineering factory. Physical model,
    # evaluator, scenario identity and instruction stay exactly the same.
    registry._SCENARIOS["lab003"] = replace(scenario, engineering_policy_factory=wrong_reference)
    try:
        result = run_episode(Settings(
            scenario_id="lab003", mode="engineering", seed=args.seed, output_dir=args.output_dir,
            allow_paid_api=False,
            label="INTENTIONAL NEGATIVE: initial-near red to yellow, other red to blue; RGB-D engineering, NOT GPT",
        ))
    finally:
        registry._SCENARIOS["lab003"] = scenario
    print(json.dumps(result, indent=2, default=str))
    evaluation = result.get("privileged_evaluation", {})
    objects = evaluation.get("objects", {})
    expected_failure = (
        result.get("status") == "task_failure"
        and evaluation.get("stable") and evaluation.get("real_actions") and evaluation.get("constraints_ok")
        and evaluation.get("protected_reference", {}).get("undisturbed") and len(objects) == 2
        and all(
            item["bilateral_grasp_observed"] and item["released"] and item["supported_height"]
            and not item["inside_destination"] and not item["support_contact"]
            for item in objects.values()
        )
    )
    return 0 if expected_failure else 1


if __name__ == "__main__":
    raise SystemExit(main())
