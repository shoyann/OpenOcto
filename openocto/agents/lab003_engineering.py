"""LAB-003 image-derived relational reference; never model-performance evidence."""
from __future__ import annotations

import numpy as np
from inspect_robots import Action, ActionChunk, PolicyBase, PolicyConfig, PolicyInfo
from scipy import ndimage

from openocto.perception import VisualTarget, ground_target


def visible_regions(rgb: np.ndarray, color: str) -> list[VisualTarget]:
    red, green, blue = (rgb[:, :, i].astype(float) for i in range(3))
    masks = {
        "red": (red > 100) & (red > green * 1.5) & (red > blue * 1.5),
        "green": (green > 75) & (green > red * 1.5) & (green > blue * 1.3),
        "blue": (blue > 100) & (blue > red * 1.5) & (blue > green * 1.2),
        "yellow": (red > 100) & (green > 80) & (red > blue * 1.7) & (green > blue * 1.7)
                  & (red < green * 1.7),
    }
    labels, count = ndimage.label(masks[color])
    candidates = []
    height, width = rgb.shape[:2]
    for label in range(1, count + 1):
        rows, cols = np.nonzero(labels == label)
        if len(rows) >= 80 and np.ptp(rows) >= 6 and np.ptp(cols) >= 6:
            target = VisualTarget(
                bbox=(float(cols.min() / (width - 1)), float(rows.min() / (height - 1)),
                      float(cols.max() / (width - 1)), float(rows.max() / (height - 1))),
                point=(float(np.mean(cols) / (width - 1)), float(np.mean(rows) / (height - 1))),
            )
            candidates.append((len(rows), target))
    return [target for _, target in sorted(candidates, key=lambda pair: pair[0], reverse=True)]


class RelationalEngineeringPolicy(PolicyBase):
    """Compare initial RGB-D surfaces; retain only the unmoved red's image anchor."""

    config = PolicyConfig()

    def __init__(self, frame, plan, emit=lambda *_: None):
        self.frame, self.plan, self.emit = frame, plan, emit
        self.calls = self.attempts = self.recovery_actions = 0
        self.inference_seconds = 0.0
        self.index = 0
        self.notes = []
        self.remaining_anchor = None

    def bind(self, info):
        self.info = PolicyInfo("openocto/engineering-relational-RGBD-NOT-GPT",
                               info.action_space, info.observation_space, info.control_hz)

    def reset(self, scene):
        self.index = self.attempts = 0
        self.notes = []
        self.remaining_anchor = None

    def act(self, observation):
        operation, position, target = "finish", None, None
        reason = "Request settling and independent evaluation."
        if self.index == 0:
            reds = visible_regions(observation.images["rgb"], "red")
            greens = visible_regions(observation.images["rgb"], "green")
            if len(reds) != 2 or len(greens) != 1:
                raise ValueError("LAB-003 reference requires two visible red blocks and one green reference")
            frame = self.frame()
            green = np.asarray(ground_target(frame, greens[0]).position)
            distances = [np.linalg.norm(np.asarray(ground_target(frame, red).position)[:2] - green[:2])
                         for red in reds]
            selected = int(np.argmin(distances))
            target = reds[selected]
            self.remaining_anchor = reds[1 - selected].point
            operation = "pick"
            reason = "Pick the initially nearer red, comparing only visible RGB-D surfaces."
        elif self.index in (1, 3):
            color = "blue" if self.index == 1 else "yellow"
            regions = visible_regions(observation.images["rgb"], color)
            if not regions:
                raise ValueError(f"LAB-003 reference cannot see the {color} destination")
            target, operation = regions[0], "place"
            reason = f"Place the held red onto the visible {color} pad."
        elif self.index == 2:
            reds = visible_regions(observation.images["rgb"], "red")
            if not reds or self.remaining_anchor is None:
                raise ValueError("LAB-003 reference lost the remaining red's image anchor")
            target = min(reds, key=lambda red: np.linalg.norm(np.asarray(red.point) - self.remaining_anchor))
            if np.linalg.norm(np.asarray(target.point) - self.remaining_anchor) > 0.06:
                raise ValueError("LAB-003 reference cannot locate the unmoved red")
            operation = "pick"
            reason = "Pick the remaining red at its remembered initial image location."
        if target is not None:
            position = ground_target(self.frame(), target).position
            self.attempts += 1
        note = {"policy": "engineering_relational_RGBD_NOT_GPT", "operation": operation,
                "reason": reason, "target": target.model_dump(mode="json") if target else None}
        self.notes.append(note)
        self.emit("tool_call", note)
        controls = self.plan(operation, position)
        self.index += 1
        return ActionChunk([
            Action(np.asarray(row, dtype=float), {
                "operation": operation, "skill_end": i == len(controls) - 1,
                "openocto_finish": operation == "finish" and i == len(controls) - 1,
            }) for i, row in enumerate(controls)
        ], control_hz=self.info.control_hz)

    def transcript(self):
        return list(self.notes)

    def close(self):
        pass
