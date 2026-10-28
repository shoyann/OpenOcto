"""Deterministic IMAGE-based controller check. Never GPT/benchmark evidence."""
from __future__ import annotations

import numpy as np
from inspect_robots import Action, ActionChunk, PolicyBase, PolicyConfig, PolicyInfo
from scipy import ndimage

from openocto.perception import VisualTarget, ground_target


def select_color_region(rgb: np.ndarray, color: str, *, large: bool) -> VisualTarget:
    pixels = rgb.astype(float)
    red, green, blue = (pixels[:, :, i] for i in range(3))
    mask = (red > 100) & (red > green * 1.5) & (red > blue * 1.5) if color == "red" else (blue > 100) & (blue > red * 1.5) & (blue > green * 1.2)
    labels, count = ndimage.label(mask)
    candidates = []
    for idx in range(1, count + 1):
        rows, cols = np.nonzero(labels == idx)
        if len(rows) >= 80 and np.ptp(rows) >= 6 and np.ptp(cols) >= 6:
            candidates.append((len(rows), rows, cols))
    if len(candidates) < (1 if large else 2):
        raise ValueError("Engineering color segmentation cannot distinguish visible vial and tray")
    _, rows, cols = (max if large else min)(candidates, key=lambda item: item[0])
    height, width = rgb.shape[:2]
    return VisualTarget(bbox=(float(cols.min() / (width - 1)), float(rows.min() / (height - 1)), float(cols.max() / (width - 1)), float(rows.max() / (height - 1))), point=(float(np.mean(cols) / (width - 1)), float(np.mean(rows) / (height - 1))))


class EngineeringPolicy(PolicyBase):
    """Known scripted order, image-only selection, genuine physics execution."""

    config = PolicyConfig()

    def __init__(self, frame, plan, emit=lambda *_: None):
        self.frame, self.plan, self.emit = frame, plan, emit
        self.calls = 0
        self.attempts = 0
        self.recovery_actions = 0
        self.inference_seconds = 0.0
        self.index = 0
        self.notes = []

    def bind(self, info):
        self.info = PolicyInfo("openocto/engineering-color-script-NOT-GPT", info.action_space, info.observation_space, info.control_hz)

    def reset(self, scene):
        self.index, self.attempts = 0, 0
        self.notes = []

    def act(self, observation):
        order = [("red", "pick"), ("red", "place"), ("blue", "pick"), ("blue", "place")]
        operation, position = "finish", None
        if self.index < len(order):
            color, operation = order[self.index]
            target = select_color_region(observation.images["rgb"], color, large=operation == "place")
            position = ground_target(self.frame(), target).position
            note = {"policy": "engineering_script_NOT_GPT", "operation": operation, "target": target.model_dump(mode="json")}
            self.notes.append(note)
            self.emit("tool_call", note)
            self.attempts += 1
        controls = self.plan(operation, position)
        self.index += 1
        actions = [Action(np.asarray(row, dtype=float), {"operation": operation, "skill_end": i == len(controls) - 1, "openocto_finish": operation == "finish" and i == len(controls) - 1}) for i, row in enumerate(controls)]
        return ActionChunk(actions, control_hz=self.info.control_hz)

    def transcript(self):
        return list(self.notes)

    def close(self):
        pass
