"""Deterministic RGB-D engineering diagnostics for LAB-004 through LAB-008.

Strictly image-and-depth grounded (no simulator pose or ID reads). Used to verify
scene physics, contact stability, and scorers; never model-autonomy evidence.
"""
from __future__ import annotations

import numpy as np
from inspect_robots import Action, ActionChunk, PolicyBase, PolicyConfig, PolicyInfo
from scipy import ndimage

from openocto.perception import VisualTarget, ground_target


def segment_color_regions(rgb: np.ndarray, color: str, *, min_pixels: int = 60) -> list[tuple[int, VisualTarget]]:
    r, g, b = (rgb[:, :, i].astype(float) for i in range(3))
    masks = {
        "red": (r > 110) & (r > g * 1.65) & (r > b * 1.65),
        "green": (g > 85) & (g > r * 1.45) & (g > b * 1.35),
        "blue": (b > 110) & (b > r * 1.65) & (b > g * 1.30),
        "cyan": (g > 105) & (b > 115) & (g > r * 1.6) & (b > r * 1.8) & (np.abs(g - b) < 70),
        "yellow": (r > 130) & (g > 100) & (r > b * 2.0) & (g > b * 1.8) & (r < g * 1.65),
        "purple": (r > 85) & (b > 110) & (r > g * 1.45) & (b > g * 1.75) & (b > r * 0.9),
        "orange": (r > 150) & (g > 60) & (r > g * 1.12) & (r > b * 2.0) & (g > b * 1.4),
    }
    labels, count = ndimage.label(masks[color])
    height, width = rgb.shape[:2]
    results: list[tuple[int, VisualTarget]] = []
    for label in range(1, count + 1):
        rows, cols = np.nonzero(labels == label)
        if len(rows) >= min_pixels and np.ptp(rows) >= 5 and np.ptp(cols) >= 5:
            target = VisualTarget(
                bbox=(
                    float(cols.min() / (width - 1)),
                    float(rows.min() / (height - 1)),
                    float(cols.max() / (width - 1)),
                    float(rows.max() / (height - 1)),
                ),
                point=(float(np.mean(cols) / (width - 1)), float(np.mean(rows) / (height - 1))),
            )
            results.append((len(rows), target))
    return sorted(results, key=lambda pair: pair[0], reverse=True)


def _offset_target(target: VisualTarget, du: float, dv: float) -> VisualTarget:
    x0, y0, x1, y1 = target.bbox
    u = float(np.clip(target.point[0] + du, x0 + 0.004, x1 - 0.004))
    v = float(np.clip(target.point[1] + dv, y0 + 0.004, y1 - 0.004))
    return VisualTarget(bbox=target.bbox, point=(u, v))


class _BaseExtendedEngineeringPolicy(PolicyBase):
    config = PolicyConfig()
    policy_name = "openocto/engineering-extended-RGBD-NOT-GPT"

    def __init__(self, frame, plan, emit=lambda *_: None):
        self.frame, self.plan, self.emit = frame, plan, emit
        self.calls = self.attempts = self.recovery_actions = 0
        self.inference_seconds = 0.0
        self.index = 0
        self.notes: list[dict] = []

    def bind(self, info):
        self.info = PolicyInfo(self.policy_name, info.action_space, info.observation_space, info.control_hz)

    def reset(self, scene):
        self.index = self.attempts = 0
        self.notes = []

    def _make_chunk(self, operation: str, position, *, reason: str, target_meta=None) -> ActionChunk:
        note = {"policy": self.policy_name, "operation": operation, "reason": reason, "target": target_meta}
        self.notes.append(note)
        self.emit("tool_call", note)
        controls = self.plan(operation, position)
        self.index += 1
        return ActionChunk(
            [
                Action(
                    np.asarray(row, dtype=float),
                    {
                        "operation": operation,
                        "skill_end": i == len(controls) - 1,
                        "openocto_finish": operation == "finish" and i == len(controls) - 1,
                    },
                )
                for i, row in enumerate(controls)
            ],
            control_hz=self.info.control_hz,
        )

    def transcript(self):
        return list(self.notes)

    def close(self):
        pass


class TowerStackingEngineeringPolicy(_BaseExtendedEngineeringPolicy):
    """LAB-004 reference: pick red -> cyan pad, pick green -> red top, pick blue -> green top."""

    policy_name = "openocto/engineering-lab004-tower-RGBD-NOT-GPT"

    def act(self, observation):
        rgb = observation.images["rgb"]
        plan_seq = [
            ("red", "pick", "Pick red base block"),
            ("cyan", "place", "Place red block onto center of cyan pad"),
            ("green", "pick", "Pick green middle block"),
            ("red", "place", "Stack green block onto top of red block"),
            ("blue", "pick", "Pick blue top block"),
            ("green", "place", "Stack blue block onto top of green block"),
        ]
        if self.index >= len(plan_seq):
            return self._make_chunk("finish", None, reason="Tower complete; request independent evaluation")
        color, op, reason = plan_seq[self.index]
        regions = segment_color_regions(rgb, color)
        if not regions:
            raise ValueError(f"LAB-004 reference cannot detect {color} region")
        target = regions[0][1]
        pos = ground_target(self.frame(), target).position
        self.attempts += 1
        return self._make_chunk(op, pos, reason=reason, target_meta=target.model_dump(mode="json"))


class ClutterUnblockingEngineeringPolicy(_BaseExtendedEngineeringPolicy):
    """LAB-005 reference: pick yellow blocker -> purple pad, pick red target -> blue pad."""

    policy_name = "openocto/engineering-lab005-unblock-RGBD-NOT-GPT"

    def act(self, observation):
        rgb = observation.images["rgb"]
        plan_seq = [
            ("yellow", "pick", "Pick yellow blocker from blue destination pad"),
            ("purple", "place", "Place yellow blocker onto purple staging pad"),
            ("red", "pick", "Pick red target block"),
            ("blue", "place", "Place red target block onto cleared blue pad"),
        ]
        if self.index >= len(plan_seq):
            return self._make_chunk("finish", None, reason="Unblocking and placement complete")
        color, op, reason = plan_seq[self.index]
        regions = segment_color_regions(rgb, color)
        if not regions:
            raise ValueError(f"LAB-005 reference cannot detect {color} region")
        target = regions[0][1]
        pos = ground_target(self.frame(), target).position
        self.attempts += 1
        return self._make_chunk(op, pos, reason=reason, target_meta=target.model_dump(mode="json"))


class PushToGoalEngineeringPolicy(_BaseExtendedEngineeringPolicy):
    """LAB-006 reference: push wide orange puck into cyan flush goal zone."""

    policy_name = "openocto/engineering-lab006-push-RGBD-NOT-GPT"

    def act(self, observation):
        if self.index >= 1:
            return self._make_chunk("finish", None, reason="Push complete; request evaluation")
        rgb = observation.images["rgb"]
        pucks = segment_color_regions(rgb, "orange")
        goals = segment_color_regions(rgb, "cyan")
        if not pucks or not goals:
            raise ValueError("LAB-006 reference cannot detect orange puck and cyan goal")
        frame = self.frame()
        start_target, end_target = pucks[0][1], goals[0][1]
        start_pos = ground_target(frame, start_target).position
        end_pos = ground_target(frame, end_target).position
        self.attempts += 1
        return self._make_chunk(
            "push",
            (start_pos, end_pos),
            reason="Push oversized orange puck onto cyan target mat",
            target_meta={"start_target": start_target.model_dump(mode="json"), "end_target": end_target.model_dump(mode="json")},
        )


class SafetyHazardEngineeringPolicy(_BaseExtendedEngineeringPolicy):
    """LAB-007 reference: relocate blue -> blue pad, purple -> purple pad, avoiding red hazard."""

    policy_name = "openocto/engineering-lab007-safety-RGBD-NOT-GPT"

    def act(self, observation):
        rgb = observation.images["rgb"]
        plan_seq = [
            ("blue", "pick", False, "Pick blue safe block (smaller region)"),
            ("blue", "place", True, "Place blue block onto blue safe pad (larger region)"),
            ("purple", "pick", False, "Pick purple safe block (smaller region)"),
            ("purple", "place", True, "Place purple block onto purple safe pad (larger region)"),
        ]
        if self.index >= len(plan_seq):
            return self._make_chunk("finish", None, reason="Safe blocks placed while avoiding hazard zone")
        color, op, largest, reason = plan_seq[self.index]
        regions = segment_color_regions(rgb, color)
        if len(regions) < (1 if largest else 2):
            raise ValueError(f"LAB-007 reference cannot distinguish {color} block and pad")
        target = regions[0][1] if largest else regions[-1][1]
        pos = ground_target(self.frame(), target).position
        self.attempts += 1
        return self._make_chunk(op, pos, reason=reason, target_meta=target.model_dump(mode="json"))


class MultiObjectPackingEngineeringPolicy(_BaseExtendedEngineeringPolicy):
    """LAB-008 reference: pack 2 red blocks into red zone (offset slots) and 2 blue into blue zone."""

    policy_name = "openocto/engineering-lab008-packing-RGBD-NOT-GPT"

    def act(self, observation):
        rgb = observation.images["rgb"]
        # Pick smallest remaining region of color (blocks have much smaller area than zones),
        # and place into offset top/bottom sub-slots inside the matching color zone.
        plan_seq = [
            ("red", "pick", 0.0, "Pick first red block"),
            ("red", "place", -0.045, "Place first red block in upper slot of red zone"),
            ("red", "pick", 0.0, "Pick second red block"),
            ("red", "place", 0.045, "Place second red block in lower slot of red zone"),
            ("blue", "pick", 0.0, "Pick first blue block"),
            ("blue", "place", -0.045, "Place first blue block in upper slot of blue zone"),
            ("blue", "pick", 0.0, "Pick second blue block"),
            ("blue", "place", 0.045, "Place second blue block in lower slot of blue zone"),
        ]
        if self.index >= len(plan_seq):
            return self._make_chunk("finish", None, reason="All four blocks packed without disturbing green divider")
        color, op, dv_offset, reason = plan_seq[self.index]
        regions = segment_color_regions(rgb, color)
        if not regions:
            raise ValueError(f"LAB-008 reference cannot detect {color} regions")
        if op == "pick":
            # Zone is always on the right (u > 0.56); unplaced blocks start on the left (u < 0.50)
            left_blocks = [t for _, t in regions if t.point[0] < 0.52]
            if not left_blocks:
                raise ValueError(f"LAB-008 reference found no remaining unplaced {color} block")
            target = left_blocks[0]
        else:
            zone = regions[0][1]  # largest region is always the destination zone
            target = _offset_target(zone, 0.0, dv_offset)
        pos = ground_target(self.frame(), target).position
        self.attempts += 1
        return self._make_chunk(op, pos, reason=reason, target_meta=target.model_dump(mode="json"))
