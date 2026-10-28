"""Standalone real contact/dynamics/render smoke test; no agent or API calls."""
import json
import os
from pathlib import Path
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image

model = mujoco.MjModel.from_xml_string('''<mujoco>
<option timestep="0.005"/>
<worldbody><light pos="0 0 3"/><geom type="plane" size="2 2 .1" rgba=".4 .4 .4 1"/>
<camera name="view" pos="1 -1 1" xyaxes=".707 .707 0 -.408 .408 .816"/>
<body pos="0 0 .5"><freejoint/><geom type="sphere" size=".05" mass=".05" rgba="1 .1 .1 1"/></body>
</worldbody></mujoco>''')
data = mujoco.MjData(model)
start = time.perf_counter()
for _ in range(400):
    mujoco.mj_step(model, data)
assert 0.045 < data.qpos[2] < 0.055, data.qpos[2]
assert data.ncon > 0
destination = Path("evidence/milestone0")
destination.mkdir(parents=True, exist_ok=True)
with mujoco.Renderer(model, height=240, width=320) as renderer:
    renderer.update_scene(data, camera="view")
    rgb = renderer.render().copy()
    renderer.enable_depth_rendering()
    depth = renderer.render().copy()
assert np.isfinite(depth).all() and (depth > 0).all()
Image.fromarray(rgb).save(destination / "physics-smoke.png")
result = {"kind": "engineering_smoke_not_gpt", "backend": "mujoco", "version": mujoco.__version__, "physics_steps": 400, "simulated_seconds": data.time, "wall_seconds": time.perf_counter()-start, "sphere_height": float(data.qpos[2]), "contacts": int(data.ncon), "render_shape": list(rgb.shape), "depth_range_m": [float(depth.min()), float(depth.max())], "passed": True}
(destination / "physics-smoke.json").write_text(json.dumps(result, indent=2)+"\n")
print(json.dumps(result, indent=2))
