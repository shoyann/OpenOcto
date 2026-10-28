# LAB-002 real physical demonstration

[![LAB-002 recorded camera preview at 2x simulation speed](lab002-engineering-preview.gif)](lab002-engineering-demo.mp4)

Preview: actual recorded frames at **2× simulation speed**, resized to 320×240.

[Watch the complete MP4](lab002-engineering-demo.mp4) · [Final observation](lab002-engineering-final.png) · [Provenance and hashes](provenance.json)

This is seed **2000** of the V0.2 common-runner validation, using the registered
LAB-002 scenario and the **scripted RGB-D engineering policy**. It is genuine
MuJoCo contact manipulation, but **does not demonstrate LLM autonomy**. No model
API was called. All three requested seeds (2000–2002) were retained and verified.
Reviewed source run: `20261028T103723Z-lab002-engineering-2000-7fae44a8`.

The full MP4 follows simulation time at original speed. It shows **4,495 physical
steps / 22.475 simulated seconds**. Video frame quantization can make the media
duration slightly longer (the encoded MP4 is 22.55 seconds). Measured wall time
was **36.436 seconds**; concurrent
validation activity means it is not a controlled performance comparison.

The independent scorer required the block's full footprint inside the destination,
actual support contact, release from the gripper, a stable 0.5-second pose window,
recorded bilateral finger grasp, nontrivial relocation and valid safety constraints.
The run terminated on independently verified success at the end of placement.

The published MP4 only moves container metadata to the beginning for browser
playback. Its complete decoded pixel stream equals the original recording. The
initial and final images are unmodified recorded frames. The original trial,
event chain, integrity manifest and Rerun recording are retained locally; source
hashes and native verification are recorded in the provenance file.

Original recorded MP4 SHA-256:
`3c7b9e31b3baf49dac30360623d03e9323dbca84c112e7f91eecb3ea86c00c92`.
Published MP4 SHA-256:
`5c6c482edcc7a95118bb0c0f3b4767368685a12bd1f87afab52d6bd06cc2f7ad`.
Both complete decoded streams have SHA-256
`45c0b470a55decf482a6f6ef3ac7e5db3069f9cf8ac8cdc6bf8c5af38e4f66d4`.

To reproduce this validation in a new output directory:

```bash
MUJOCO_GL=egl uv run --frozen python scripts/validate_scenarios.py \
  --scenario lab002 --seeds 2000 2001 2002 --output runs/my-lab002-validation
```

Do not reuse an existing output directory. This command records all outcomes,
including failures, and never substitutes an engineering result for a model result.
