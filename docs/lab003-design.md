# LAB-003 design: relational sorting with a protected reference

Status: design frozen before implementation; development physics validation passed (see lab003-development-results.md). Clean-install and visual-agent acceptance are separate.
Scenario ID: `lab003`; display name LAB-003. Declared revision: `lab003-v0.3`.
Scoring version: `lab003-relational-stability-v1`.

## Task and permitted observations

The public instruction is constant across seeds:

> Place the red block that starts closest to the green reference block onto the blue pad. Place the other red block onto the yellow pad. Leave the green block undisturbed throughout.

There are three visible free rigid blocks: two visually identical red blocks and one green reference block. Blue and yellow pads are separate, meaningful destinations. There is no required manipulation order. The assignment is determined once from the initial settled scene, never recomputed after an object moves.

The visual agent receives rendered RGB, this instruction, image-coordinate tool contracts, and the existing public action/status feedback. It does not receive simulator positions, body IDs, the answer mapping, scorer state, segmentation, or privileged reference-policy inputs. Existing RGB-D grounding converts its selected image targets into physical commands.

The task requires initial relational selection, remembering the two red identities while the scene changes, two separate placements, and protecting a third object. Color matching alone cannot select the correct red block. A fixed row-to-destination sequence fails the balanced layouts.

## Frozen physical configuration

All units are metres, kilograms, radians, or seconds unless indicated.

| Parameter | Value |
| --- | --- |
| Block half-size, all three | (0.025, 0.018, 0.025) |
| Block mass, all three | 0.08 |
| Block friction / contact dimension | (1.3, 0.02, 0.002) / 4 |
| Red color | (0.88, 0.025, 0.025, 1) |
| Green color | (0.025, 0.65, 0.08, 1) |
| Blue pad center XY | (0.62, -0.17) |
| Yellow pad center XY | (0.62, 0.17) |
| Pad half-size XY | (0.075, 0.075) |
| Pad top Z | 0.012 |
| Pad friction | (1, 0.02, 0.001) |
| Blue color | (0.035, 0.15, 0.85, 1) |
| Yellow color | (0.90, 0.75, 0.025, 1) |
| Panda grasp profile | (0.015, 0.030, 0.037), unchanged LAB-002 profile |
| Physics/control timestep | Existing Panda 0.005 |
| Episode physical-step budget | 20,000 |
| Stability window | Existing Panda 0.5 |
| Required position/orientation stability | Existing Panda < 0.002 / < 0.05 |
| Support-height tolerance | < 0.006 |
| Support-contact distance | < 0.002 |
| Minimum red horizontal displacement | > 0.05 |
| Maximum protected translation throughout | <= 0.005 |
| Maximum protected orientation excursion throughout | <= 0.05 |
| Initial nearest-distance margin | >= 0.05 |

The source dimensions and downward grasp profile are copied from physically validated LAB-002. Pads are fixed collision geometry. Objects move only through ordinary MuJoCo contact after reset; there are no welds, forced attachments, object teleports, success shortcuts, or special controller routes.

## Reset distribution and frozen acceptance seeds

Frozen seeds: **3000, 3001, 3002, 3003**.

Every reset uses the seeded NumPy generator and writes only free-joint MjData poses:

1. Draw a permutation assigning the two internal red bodies to rows -1 and +1.
2. For each row, draw red X uniformly in [0.345, 0.375] and red Y uniformly within 0.012 of row * 0.15.
3. Set green X uniformly in [0.465, 0.475].
4. For even seeds use green Y uniformly in [-0.09, -0.07]; for odd seeds use [0.07, 0.09].
5. All blocks start at Z 0.025 with identity quaternion and zero reset velocity.

The parity is an internal layout-balancing mechanism, not an answer communicated to a visual policy. The initial relation is calculated using Euclidean XY distance between the settled physical block centers. Both red blocks share the same size and settled support plane. Reset asserts a nearest-distance gap of at least 0.05 and valid separation. A failed assertion is a technical failure, not an invisible resampling retry.

These bounds give at least 40 mm of X footprint clearance between red and green blocks, at least 45 mm between green and pad, and a minimum red/green center-distance gap of roughly 67 mm between near and far candidates. All vertical picks and placements remain within the existing target workspace. Existing high transport paths clear the 50 mm blocks. Rendering and real execution must validate visibility and actual clearance before acceptance.

Pad positions, colors, geometry, and model options never change by seed. Reset variation belongs to MjData, leaving the compiled physical model and the versioned physics configuration constant across the acceptance set.

## Independent scorer and trajectory evidence

After normal reset settling, freeze each initial block pose and determine the nearer red block independently. Map nearer red to blue and farther red to yellow.

During every real physical control step:

- Record bilateral finger contact for each red block separately, with the existing closing/aperture conditions.
- Track maximum translation and quaternion-angle excursion of green relative to its initial pose.
- Latch any bilateral grasp of green as protected-object disturbance.
- Retain the existing shared safety checks and physical step accounting.

Each assigned red block must independently satisfy all of the following:

- Its entire rotated projected footprint lies within the correct pad.
- Its lower face is within the support-height tolerance of that pad's top.
- It has actual contact with that pad.
- It is released from both fingers.
- Bilateral physical grasp of that same red block was previously observed.
- Horizontal displacement from its initial position exceeds 0.05.

Overall success additionally requires the existing 0.5-second position and orientation stability predicates for all three blocks, more than 100 control steps, cumulative arm motion greater than 0.10, no shared safety violation, and green's trajectory-level pose limits. Returning green to its initial location cannot erase a disturbance. A disturbed reference is a task failure; unsafe physical motion separately retains the existing safety-abort semantics.

The model's finish/success claims never determine success. Final output exposes normal recorded evaluator evidence only after execution; public policy feedback does not expose the hidden assignment or predicate state.

## RGB-D engineering reference

Implement a small LAB-003-owned policy with the existing frame, plan, and emit interface. Do not change common GPT/external policies or the Panda controller.

1. From initial RGB, find two red connected components and the green component using image color masks.
2. Ground selected visible top points through the existing depth and calibration path.
3. Compare image-derived red-to-green XY distances to choose the blue-bound red.
4. Remember the other red's initial image anchor.
5. Execute real pick and place using a fresh image for the blue pad target.
6. On a fresh image, select the still-unmoved red nearest its remembered initial image anchor.
7. Execute real pick and place on the yellow pad and finish.

Record the image bbox/point selections and policy explanations. No simulator object identity, initial world pose, seed-specific answer, or scorer state may enter this reference policy. It remains engineering evidence, never LLM-performance evidence.

## Tests and acceptance

Required focused tests:

- Deterministic seeds, balanced nearest-row assignments, separation/margin invariants, and identical physics configuration fingerprints across the four seeds.
- Independent successes on all frozen seeds through actual RGB-D reference actions and normal scoring.
- Incorrect destination and swapped-red assignment rejected even when both reds are supported and stable.
- A correct first placement without the second rejected as incomplete.
- Protected-object movement rejected; moving it back does not clear the trajectory latch.
- Actual out-of-workspace commands rejected before physical integration, retaining existing safety semantics.
- Missing bilateral-grasp evidence rejected.
- Full-footprint, contact, release, support-height, and stability failures independently rejected.
- Public observations and tool responses do not reveal the private assignment or pose history.
- Physical configuration and scorer changes alter the fingerprint; report-only edits do not.

Negative physical fixtures may use privileged test-only action targets and must be labeled as such. Reference acceptance uses actual rendered RGB-D and the common runner. Failed experiments are retained and reported. Any geometry adjustment requires updating this document and the physical configuration before the seeds become final benchmark evidence.

## Versioned physics fingerprint

Register a LAB-003 physics configuration provider using the existing Panda fingerprint machinery. Include the compiled model, controller/grasp parameters, actual reset/step implementation, independent evaluator, scorer, and all task thresholds.

Explicitly include semantic implementation digests for any new private scoring/contact/layout helper that is not directly traversed by the current fingerprint implementation. Do not assume it recursively fingerprints helper calls. Record task parameters as a canonical configuration object. Reporting, names, prose, logging, and artifact presentation remain outside physical compatibility.

Historical LAB-001/LAB-002 records and their compatibility rules remain unchanged. LAB-003 introduces a separate scenario revision and scoring version.

## Implementation ownership

Add a new world, scenario spec, scenario-owned engineering policy, tests, and this document. Coordinate only the explicit built-in registration with the plugin milestone owner. Reuse Inspect Robots, the shared runner, shared Panda controller, shared grounding, policies, recording, and independent scorer lifecycle.
