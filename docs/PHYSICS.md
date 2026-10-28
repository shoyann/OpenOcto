# Physical implementation

V0.2 extracts the shared Panda simulation and controller into `PandaWorld`.
LAB-001 retains its original geometry, reset sequence, controller parameters and
`lab001-stability-v2` predicate. The LAB-001 sections below document that preserved
implementation; their earlier engineering measurements remain V0.1 history.

The active backend is MuJoCo 3.3.7. One public four-dimensional control vector
`[x, y, z, gripper_open]` causes exactly one `mj_step` of 0.005 seconds. This
includes holds, closing, opening and settling. Scene initialization uses 100
settling steps before the trial's separately counted control budget begins.

The robot is the seven-axis Franka Emika Panda and its two-finger parallel
gripper from Google DeepMind MuJoCo Menagerie commit
`f3b6013629c7b94f8ee93fd977b161fa8350f9bc`. Files in
`openocto/worlds/assets/panda` retain their Apache-2.0 license and are unmodified.
The runtime constructs a scene around that model, removes its standalone home
keyframe (the scene adds free joints), adds a grasp-center site, sets timestep
and lighting, and adds laboratory primitive geometry. Stock actuator gains and
joint limits are retained. The XML builder is original MIT-licensed code.

The sample containers are opaque, rigid cylinders: body radius 18 mm, cap
radius 19 mm, overall height 75 mm, total mass 63 g. Trays have a 150 mm square
interior, a 16 mm top surface and physical raised walls. The workbench, trays,
vials and robot have real collision geometry; gravity and contact forces move
the vials. There are no grasp welds, attachments, object teleports or forced
object trajectories. Object pose assignment occurs only during reset (and in
one clearly labeled safety fault-injection test).

## Controller and safety scope

Mink 0.0.13 with the DAQP solver supplies inverse kinematics, joint limits and
posture regularization. The kinematic solve uses a separate MuJoCo configuration;
only actuator targets are written to the live robot. Each path uses quintic
easing and a joint-target slew bound of 0.012 rad per 5 ms step. When holding a
vial, peak Cartesian speed is limited to 0.12 m/s. An initial 8/10 engineering
batch exposed slipping/tipping during faster cross-table transport; the speed
bound was added in response to that measured failure.

Picking approaches vertically, closes the real tendon-driven gripper, then
lifts. Placing approaches at clearance height, lowers, opens and retreats.
These are generic vial primitives using known dimensions. They receive only a
grounded surface point; they cannot choose an object identity or destination.
Tactile feedback reports whether both fingers contact the same external dynamic
body, with aperture consistent with a grasp. No body identity is returned.

Safety constraints include workspace and height bounds, finite controls,
MuJoCo joint limits, motion speed limits and contact monitoring. A container
leaving the workbench or a non-gripper arm link penetrating an external lab
asset by over 3 mm raises a persistent safety abort. Intentional finger contacts
and the pedestal mounting are excluded. This is a conservative controller for
this fixed, sparse workstation, not a collision-free planner for arbitrary
clutter. The evaluator requires constraints to remain valid.

## RGB-D calibration

The fixed camera is at `[0.43, 0, 1.80]` metres and looks directly down with a
25 degree vertical field of view. Default resolution is 640 by 480. MuJoCo's
metric optical-axis depth renderer is used. Intrinsics are
`fx = fy = height / (2*tan(fovy/2))`; the OpenCV principal point is
`((width-1)/2, (height-1)/2)`. Extrinsics convert MuJoCo's camera right/up/back
basis to OpenCV right/down/forward with `diag(1,-1,-1)`. A real rendered-vial
backprojection test verifies world-surface error below 2 mm.

## Independent scoring

Only `LabWorld.evaluate` reads labeled container/tray ground truth. It checks
full-radius containment in the matching tray, supported height, upright pose,
nontrivial executed robot motion, no safety violation and at least 0.5 seconds
of pose stability. Across that window, position excursion must remain below
2 mm and the maximum quaternion angle between **any pair** of samples must be
below 0.05 radians. This rejects transient placement and oscillating or rotating
objects even when the first and last samples coincide. Instantaneous linear and
angular velocities are retained as diagnostics. A single velocity snapshot was
found to be sensitive to numerical contact jitter despite stable pose history,
so it is not the stability predicate. This criterion is versioned
`lab001-stability-v2`; earlier batches used provisional criteria. Each `finish`
skill adds two seconds (400 steps at the default timestep) of actual budgeted
physical settling. The score never goes to agent observations or tool feedback.

## Engineering evidence

`MUJOCO_GL=egl uv run python -m scripts.physics_rgbd_engineering` executes the
ten fixed seeds using explicitly scripted color-component selection. Its
selections use rendered RGB and calibrated depth; simulator poses are read only
by the final scorer. This validates integration and records genuine frame video
and sampled replay states, but it is **not GPT autonomy and never an official
benchmark**. `scripts.physics_engineering` is a still more isolated controller
smoke that intentionally selects privileged points and is labeled accordingly.

For the live GPT path use the application benchmark command documented in the
README. An engineering success cannot satisfy the live GPT acceptance criteria.

### Measured engineering run, 28 October 2026

The final run is `artifacts/engineering-final-current/aggregate.json`. All ten
seeds, 1000 through 1009, passed `lab001-stability-v2` with the final controller.
They consumed 8,551–9,593 real physics steps (42.755–47.965 simulated seconds).
Across all final stability windows, maximum positional excursion was 0.3304 mm
and maximum orientation excursion was 0.01068 radians. The nine runs without
continuous video rendering averaged 5.992 wall-clock seconds; the first run with
10 fps rendering/encoding took 43.337 seconds. These are engineering measurements
on this WSL host, not GPT performance statistics.

Earlier folders retain diagnostic failures and superseded criteria. In
particular, `engineering-rgbd-final` predates the final stability criterion and
must not be cited as evidence for the final scorer. The final source passes
eight real-physics checks including missed grasp, wrong-color physical placement,
coordinate calibration, deterministic reset, workspace safety and rejection of
transit or rotation in the stability window. The 70 vendored Panda files match
the pinned upstream bytes; `panda-asset-manifest.json` records all hashes.

## LAB-002: rectangular-block relocation

The separate `RelocationWorld` adds a free rigid block measuring 50 × 36 × 50 mm
with mass 80 g, and a 160 mm square destination pad 12 mm high. Its initial XY
position is seeded around the starting region; orientation is fixed. It shares
the Panda integration, camera, contact monitoring and actuator controller.
Shape-specific approach, grasp and placement offsets live in its `GraspProfile`.
They account for the block's dimensions without assigning an object pose during
the trial, adding a weld or attaching it to the gripper.

The `lab002-stability-v1` evaluator independently requires the block's entire
projected footprint to lie inside the destination, its lower surface to be at
the pad support height within 6 mm, actual block/pad contact, release from the
gripper, real robot motion, recorded bilateral grasp contact, at least 50 mm of
horizontal relocation, and no safety violation. Position and orientation must
remain stable over 0.5 simulated seconds, using the same 2 mm / 0.05 rad excursion
limits. It permits stable supported block orientations; it does not require an
upright block. No success claim from a policy affects this predicate.

The [V0.2 report](v0.2-execution-report.md) records all physical validation stages,
the numerical LAB-001 regression and the three fixed-seed LAB-002 trials. These
are scripted RGB-D engineering diagnostics, separate from model evaluations.
