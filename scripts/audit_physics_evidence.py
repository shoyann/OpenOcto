"""Read-only evidence calculations; never creates a benchmark score."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from openocto.worlds.lab001 import ASSETS, LabWorld, MENAGERIE_COMMIT


def main():
    files = []
    for path in sorted(ASSETS.rglob("*")):
        if path.is_file():
            files.append(
                {
                    "path": str(path.relative_to(ASSETS)),
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    manifest = {
        "source": "https://github.com/google-deepmind/mujoco_menagerie",
        "commit": MENAGERIE_COMMIT,
        "subdirectory": "franka_emika_panda",
        "license": "Apache-2.0",
        "unmodified": True,
        "file_count": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "files": files,
    }
    Path("docs/panda-asset-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    estimates = []
    with LabWorld(render=False) as world:
        for seed in range(1000, 1010):
            data = np.load(f"artifacts/engineering-rgbd-final/{seed}/replay.npz")
            q = data["qpos"]
            dt = float(np.diff(data["simulated_seconds"][-2:])[0])
            velocity = np.zeros(world.model.nv)
            mujoco.mj_differentiatePos(world.model, velocity, dt, q[-2], q[-1])
            item = {
                "seed": seed,
                "sample_time": float(data["simulated_seconds"][-1]),
                "interval_seconds": dt,
                "objects": [],
            }
            for i in range(2):
                dof = world.model.joint(f"sample_{i}_joint").dofadr[0]
                item["objects"].append(
                    {
                        "linear_m_per_s": float(np.linalg.norm(velocity[dof : dof + 3])),
                        "angular_rad_per_s": float(np.linalg.norm(velocity[dof + 3 : dof + 6])),
                    }
                )
            estimates.append(item)
    report = {
        "method": "MuJoCo mj_differentiatePos between last two recorded qpos samples; finite-difference estimates, not original instantaneous qvel",
        "scope": "Post-hoc stability corroboration only. Original 10-seed batch preceded additional instantaneous speed thresholds. No new trial or score is claimed.",
        "linear_threshold": 0.02,
        "angular_threshold": 0.15,
        "estimates": estimates,
    }
    Path("artifacts/engineering-rgbd-final/velocity-corroboration.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "asset_files": len(files),
                "asset_bytes": manifest["total_bytes"],
                "max_sampled_linear_speed": max(o["linear_m_per_s"] for t in estimates for o in t["objects"]),
                "max_sampled_angular_speed": max(
                    o["angular_rad_per_s"] for t in estimates for o in t["objects"]
                ),
            }
        )
    )


if __name__ == "__main__":
    main()
