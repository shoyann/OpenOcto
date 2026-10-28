# Environment and dependency verification

Measured on 2026-10-28. The machine is Windows with WSL2 Ubuntu, not bare-metal
Ubuntu. The table below summarizes the local hardware diagnostic; raw host
captures are retained locally and excluded from the published repository.

| Component | Observed / selected |
|---|---|
| Host physical memory | 34,156,089,344 bytes (Windows CIM) |
| WSL OS | Ubuntu 26.04 LTS, x86_64 |
| CPU | Intel Core i9-13900HX, 32 logical processors visible |
| WSL RAM | About 15 GiB |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12,227 MiB |
| NVIDIA driver | WSL UMD 610.43.02; host KMD 610.62 |
| Disk | Approximately 867 GiB free in WSL during initial inspection |
| System Python | 3.14.4 (not used for project) |
| Project Python | CPython 3.11.15, user-managed uv |
| Graphics | EGL renderer tested; WSLg DISPLAY=:0; Vulkan loader found, vulkaninfo unavailable |

## Backend selection

NVIDIA's [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)
list 32 GB RAM and 16 GB VRAM minimum, with Ubuntu 22.04/24.04 as listed Linux
systems. This WSL allocation and 12 GB GPU do not meet the memory minima; Ubuntu
26.04 is also outside that listed OS matrix. A full Isaac installation/smoke test
was therefore not reasonably feasible and was **not attempted**. No driver,
system-package or WSL memory settings were changed.

The release-specific [Isaac Lab 2.3 installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/index.html)
documents Isaac Sim 5.1.0 with Python 3.11. This is a documented compatible
historical reference, not the tested backend. Current [Isaac Lab installation](https://isaac-sim.github.io/IsaacLab/main/source/isaaclab/installation.html)
has moved to Python 3.12 and optional Isaac Sim 6.2; it still calls for at least
16 GB VRAM and 32 GB RAM for full Isaac Sim workflows. Neither version is silently
substituted for MuJoCo, and cross-backend comparisons are not produced.

**Active backend: MuJoCo 3.3.7**, CPU dynamics with EGL RGB-D rendering. A
standalone sphere-drop test executed 400 physical steps (2 simulated seconds),
settled into a real contact, and rendered RGB and metric depth. The original
results and frame are retained locally in `evidence/milestone0/`. Run
`python scripts/physics_smoke.py` to generate a new local check.

## Tested dependency matrix

Exact transitive versions and hashes are in `uv.lock`. Main pins:

| Package | Version | Purpose |
|---|---|---|
| inspect-robots | 0.60.0 | Evaluation lifecycle, controller, ActionChunk, logging |
| inspect-robots-agent | 0.28.0 | Official OpenAI Responses client and message types |
| mujoco | 3.3.7 | Genuine rigid-body dynamics, contact and renderer |
| mink | 0.0.13 | Existing differential IK / joint constraints |
| numpy | 2.4.6 | Geometry and data |
| scipy | 1.17.1 | Scientific geometry support |
| pydantic | 2.14.1 | Explicit validated configuration/coordinates |
| fastapi / uvicorn | 0.162.0 / 0.54.0 | Local operator dashboard |
| imageio / imageio-ffmpeg | 2.38.1 / 0.6.0 | Actual simulator frame recording |
| pillow | 13.0.0 | RGB encoding |
| rerun-sdk | 0.40.0 | Actual Inspect Robots replay recording |

Inspect Robots' release source was inspected at tag v0.60.0, commit
`095172fb8452ac1d47da49834df4d3faa562e4ee`. Core and plugin are installed from
pinned releases, not copied or modified. The plugin's next development version
0.29.0 was not on PyPI; the actual release-compatible 0.28.0 is used.

The public `ResponsesClient` and custom `Policy` adaptation are documented in
`architecture.md`. OpenAI's [image input](https://developers.openai.com/api/docs/guides/images-vision)
and [function calling](https://developers.openai.com/api/docs/guides/function-calling)
interfaces were checked before implementation.
