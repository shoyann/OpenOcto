# Third-party components and assets

OpenOcto original source is MIT, copyright 2026 Rozooka Industries. That license
does not replace dependency or asset licenses. Exact Python packages, versions
and distribution hashes are pinned in `uv.lock` and `requirements.lock.txt`.

| Component | License / provenance | Use |
|---|---|---|
| [Inspect Robots](https://github.com/robocurve/inspect-robots/tree/v0.60.0) 0.60.0 | MIT, upstream LICENSE | Installed evaluation framework; no copied fork |
| inspect-robots-agent 0.28.0 | MIT, same release tree | Public Responses client and message types |
| [MuJoCo](https://github.com/google-deepmind/mujoco/tree/3.3.7) 3.3.7 | Apache-2.0 | Simulator and renderer, installed dependency |
| [MuJoCo Menagerie Franka Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/f3b6013629c7b94f8ee93fd977b161fa8350f9bc/franka_emika_panda) | Apache-2.0; license and upstream README retained in `openocto/worlds/assets/panda/` | Vendored robot MJCF and meshes |
| [Mink](https://github.com/kevinzakka/mink) 0.0.13 | Apache-2.0 | Existing inverse kinematics solver / joint limits |
| NumPy / SciPy | BSD-3-Clause, bundled dependency notices apply | Numeric processing |
| Pydantic / FastAPI | MIT | Validation and local HTTP API |
| Uvicorn | BSD-3-Clause | Local HTTP server |
| HTTPX | BSD-3-Clause | Official OpenAI endpoint transport |
| Rerun SDK 0.40.0 | Apache-2.0 / MIT, upstream dependency notices apply | Inspect Robots structured replay |
| Pillow | HPND / upstream license | RGB image encoding |
| ImageIO / imageio-ffmpeg | BSD-2-Clause Python wrappers | Frame and video export |
| FFmpeg executable supplied by imageio-ffmpeg | **Separate GPL-3.0-or-later binary** in the tested wheel | Invoked as an external process; not vendored in this repository |

The tested imageio-ffmpeg 0.6.0 distribution downloads/installs FFmpeg
`7.0.2-static` from the package wheel. Its `-L` output identifies GPL version 3
or later, with `--enable-gpl --enable-version3`. The binary is not part of this
repository's MIT source. Retain its notices and follow its corresponding source
requirements if redistributing a bundled executable or environment. Upstream:
[FFmpeg legal and license information](https://ffmpeg.org/legal.html) and
[binary distributor](https://johnvansickle.com/ffmpeg/).

Panda asset source revision: `f3b6013629c7b94f8ee93fd977b161fa8350f9bc`.
The vendored `panda.xml`, mesh files and upstream notices are unmodified.
OpenOcto constructs a derived runtime scene in memory, adding the workbench,
lights, camera, two primitive containers and trays, and gripper control site.
These LAB-001 primitive geometries are authored in OpenOcto; no external textures,
Isaac assets, transparent glass, fluid simulations, or proprietary models are used.

All dependencies remain separately identifiable installed packages. No OpenRUA,
Claude, Gemini, local VLA, model weights or paid cloud resources are included.
