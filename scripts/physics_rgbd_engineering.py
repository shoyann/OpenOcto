"""Scripted RGB-D/physics validation, explicitly NOT a GPT benchmark.

Color segmentation replaces GPT solely for an engineering test. Target positions
come from rendered pixels and depth, never simulator poses. Ground truth is read
only by the evaluator after execution. Records are kept in a distinct directory.
"""

from __future__ import annotations
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import time

import imageio.v2 as imageio
import mujoco
import numpy as np
from scipy import ndimage
from PIL import Image

from openocto.perception import RGBDFrame, VisualTarget, ground_target
from openocto.worlds.lab001 import LabWorld, MENAGERIE_COMMIT


def select(frame: RGBDFrame, color: str, object_kind: str) -> VisualTarget:
    """Visible connected components; does not accept or inspect a LabWorld."""
    rgb = frame.rgb.astype(float)
    channel = 0 if color == "red" else 2
    others = [i for i in range(3) if i != channel]
    mask = (
        (rgb[:, :, channel] > 100)
        & (rgb[:, :, channel] > 1.35 * rgb[:, :, others[0]])
        & (rgb[:, :, channel] > 1.35 * rgb[:, :, others[1]])
    )
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    slices = ndimage.find_objects(labels)
    candidates = np.array(
        [i for i in np.flatnonzero(sizes > 80) if all(s.stop - s.start >= 8 for s in slices[i - 1])]
    )
    if len(candidates) < (2 if object_kind == "vial" else 1):
        raise ValueError("Visible target not found in engineering segmentation")
    selected = candidates[
        np.argmin(sizes[candidates]) if object_kind == "vial" else np.argmax(sizes[candidates])
    ]
    ys, xs = np.where(labels == selected)
    h, w = frame.rgb.shape[:2]
    return VisualTarget(
        point=(float(xs.mean() / (w - 1)), float(ys.mean() / (h - 1))),
        bbox=(
            float(xs.min() / (w - 1)),
            float(ys.min() / (h - 1)),
            float(xs.max() / (w - 1)),
            float(ys.max() / (h - 1)),
        ),
    )


def run(seed: int, out: Path, video: bool) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    writer = (
        imageio.get_writer(str(out / "video.mp4"), fps=10, codec="libx264", macro_block_size=16)
        if video
        else None
    )
    result = {
        "kind": "engineering-scripted-RGBD-not-GPT",
        "official_benchmark": False,
        "seed": seed,
        "backend": "mujoco",
        "backend_version": mujoco.__version__,
        "asset_commit": MENAGERIE_COMMIT,
        "model_calls": 0,
        "actions": [],
    }
    states, controls, timestamps = [], [], []
    try:
        with LabWorld(seed=seed) as world:
            initial = world.observe_rgbd()
            Image.fromarray(initial.rgb).save(out / "initial.png")
            for color in ("red", "blue"):
                for op, kind in (("pick", "vial"), ("place", "tray")):
                    frame = world.observe_rgbd()
                    target = select(frame, color, kind)
                    grounded = ground_target(frame, target)
                    actions = world.plan_skill(op, grounded.position)
                    for action in actions:
                        world.step(action)
                        if world.control_steps % 20 == 0:
                            states.append(world.data.qpos.copy())
                            controls.append(world.data.ctrl.copy())
                            timestamps.append(world.control_steps * world.dt)
                            if writer is not None:
                                writer.append_data(world.render())
                    feedback = world.skill_result(op)
                    result["actions"].append(
                        {
                            "operation": op,
                            "engineering_color": color,
                            "selection": target.model_dump(),
                            "grounded": asdict(grounded),
                            "feedback": feedback,
                        }
                    )
                    Image.fromarray(world.render()).save(out / f"{color}-{op}.png")
                    if op == "pick" and not feedback["grasp_detected"]:
                        raise RuntimeError("engineering_grasp_failed")
            for action in world.plan_skill("finish"):
                world.step(action)
            result["evaluation"] = world.evaluate()
            result["status"] = "success" if result["evaluation"]["success"] else "task_failure"
            result["control_steps"] = world.control_steps
            result["simulated_seconds"] = world.control_steps * world.dt
            Image.fromarray(world.render()).save(out / "final.png")
            if writer is not None:
                for _ in range(10):
                    writer.append_data(world.render())
    except Exception as exc:
        result["status"] = "engineering_error"
        result["error_category"] = type(exc).__name__
        result["error"] = str(exc)
    finally:
        if writer is not None:
            writer.close()
    result["wall_seconds"] = time.perf_counter() - started
    np.savez_compressed(
        out / "replay.npz",
        qpos=np.asarray(states),
        ctrl=np.asarray(controls),
        simulated_seconds=np.asarray(timestamps),
    )
    (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1000, 1010)))
    parser.add_argument("--output", type=Path, default=Path("artifacts/engineering-rgbd"))
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    results = []
    for i, seed in enumerate(args.seeds):
        result = run(seed, args.output / str(seed), video=i == 0 and not args.no_video)
        results.append(result)
        print(
            json.dumps(
                {key: result.get(key) for key in ("seed", "status", "control_steps", "wall_seconds", "error")}
            ),
            flush=True,
        )
    summary = {
        "kind": "engineering-scripted-RGBD-not-GPT",
        "official_benchmark": False,
        "model_calls": 0,
        "seeds": args.seeds,
        "successes": sum(r["status"] == "success" for r in results),
        "results": results,
    }
    (args.output / "aggregate.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
