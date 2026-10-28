"""Compare recorded engineering trajectories without modifying either run set."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(before: Path, after: Path, seeds: list[int]) -> dict:
    rows = []
    for seed in seeds:
        previous = json.loads((before / str(seed) / "result.json").read_text())
        current = json.loads((after / str(seed) / "result.json").read_text())
        arrays = {}
        with np.load(before / str(seed) / "replay.npz") as old, np.load(after / str(seed) / "replay.npz") as new:
            for key in old.files:
                equal = np.array_equal(old[key], new[key])
                arrays[key] = {
                    "exactly_equal": bool(equal), "old_shape": list(old[key].shape),
                    "new_shape": list(new[key].shape),
                    "maximum_absolute_difference": float(np.max(np.abs(old[key] - new[key])))
                    if old[key].shape == new[key].shape and old[key].size else None,
                }
        images = {}
        for image in ("initial.png", "final.png"):
            images[image] = (
                hashlib.sha256((before / str(seed) / image).read_bytes()).digest()
                == hashlib.sha256((after / str(seed) / image).read_bytes()).digest()
            )
        rows.append({
            "seed": seed, "before_status": previous["status"], "after_status": current["status"],
            "before_steps": previous["control_steps"], "after_steps": current["control_steps"],
            "evaluation_exactly_equal": previous["evaluation"] == current["evaluation"],
            "sampled_trajectories": arrays, "image_bytes_equal": images,
        })
    return {
        "kind": "engineering_migration_regression_NOT_MODEL",
        "seeds": seeds, "results": rows,
        "exact_physical_regression_pass": all(
            row["before_status"] == row["after_status"] == "success"
            and row["before_steps"] == row["after_steps"] and row["evaluation_exactly_equal"]
            and all(item["exactly_equal"] for item in row["sampled_trajectories"].values())
            for row in rows
        ),
        "note": "Compares fresh before/after engineering runs; does not overwrite or reinterpret V0.1 model evidence.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(1000, 1010)))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.before, args.after, args.seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"exact_physical_regression_pass": result["exact_physical_regression_pass"], "seeds": args.seeds}))


if __name__ == "__main__":
    main()
