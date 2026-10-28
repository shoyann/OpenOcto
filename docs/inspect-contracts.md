# Inspect Robots integration, verified interfaces

OpenOcto pins `inspect-robots==0.60.0` and `inspect-robots-agent==0.28.0` from
PyPI. The source inspected before implementation is tag `v0.60.0`, commit
`095172fb8452ac1d47da49834df4d3faa562e4ee` in
[robocurve/inspect-robots](https://github.com/robocurve/inspect-robots/tree/095172fb8452ac1d47da49834df4d3faa562e4ee).
The upstream repository is not vendored or patched. Both packages are MIT.

## Execution and evaluation

`openocto.evaluation.runner.run_episode` builds an actual `Scene`, `Target`,
`Task` and scenario-configured `ScenarioScorer`, then calls the public `inspect_robots.eval`. The framework
owns trial lifecycle, compatibility checks, `DefaultController` chunk scheduling,
per-action `ClampApprover`, termination, action sidecars, frame sidecars and native
JSON evaluation logs. OpenOcto adds a recording sink and optional upstream
`RerunSink`, plus a read-only `before_scoring` callback.

`MujocoEmbodiment` implements `EmbodimentBase.reset/step/close` and advertises the
actual Cartesian 4D action space: `[world_x, world_y, world_z, gripper_open]`.
It uses `eef_abs_pose`, `rotation_repr=none` and `gripper=continuous`; orientation
is fixed downward by the conventional controller. Every `Action` crosses the
Inspect approver and executes exactly one `mj_step`. A motion skill returns an
`ActionChunk` containing every real control setpoint. The framework's `max_steps`
therefore counts actual physics steps instead of high-level tool calls. The
counter remains truthful if a safety fault is detected after integration.

The default 5 ms timestep gives 200 Hz. Physics pauses during GPT calls and
operator pause. Initial scene construction and Inspect reset each settle for
100 steps before the episode; the separate `initialization_physics_steps=200`
metric records that setup work. Final settling is an explicit skill chunk and
consumes the trial budget. No scorer advances physics outside the budget.

LAB-001 uses `Scene.init_seed` directly for the exact fixed layout seeds
1000–1009. Inspect's CRC-derived rollout seed is also recorded under
`inspect_derived_seed`; it is not silently substituted for the layout seed.

## OpenAI adapter

The pinned `LLMAgentPolicy` generates joint/Cartesian motion tools from the
embodiment space. It has no public hook for replacing that generated toolset
with validated image-space bounding boxes. OpenOcto therefore supplies the small
`VisualPolicy(PolicyBase)` adapter and reuses the plugin's public
`ResponsesClient`, `Provider`, `AssistantMessage` and PNG encoder.

Each registered scenario supplies public tool capabilities. Both current Panda
tasks offer `pick`, `place`, `observe_scene`, `get_robot_status` and `finish`;
the generic policy derives schemas and operation routing from those capabilities.
Pick/place arguments carry a normalized bounding box, an image point and a
brief decision explanation. Python validates coordinates, measured depth,
calibration, geometric confidence and reachable workspace before planning.
`visual_grounding` audit events retain calibration, sampled optical depth,
confidence, pixel and estimated world point so the backprojection is reviewable.
These values are derived from RGB-D; no object transform lookup is used.

The official [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create),
[image inputs](https://developers.openai.com/api/docs/guides/images-vision) and
[function calling](https://developers.openai.com/api/docs/guides/function-calling)
documentation were consulted. The endpoint is fixed to
`https://api.openai.com/v1/responses`; no provider routing fallback is enabled.

Two pinned-client limitations are isolated in `MeteredTransport`:

- The upstream Responses parser discards usage metadata. The transport records
  only returned numeric token totals and actual HTTP attempt counts.
- The client does not expose the output-token limit or strict/parallel tool
  settings. The transport adds the documented `max_output_tokens`, strict
  function schemas and `parallel_tool_calls=false` to the request.

The client performs one HTTP attempt per call; there are no hidden paid network
retries. Transport failures and call/no-progress guards are technical aborts.
Manipulation failures may be observed and retried until the physics budget is
used; no fixed two-retry rule exists. Offline tests cover five invalid selections
followed by a valid sixth selection, without claiming that fixture is GPT evidence.

The upstream client internally retains encrypted Responses reasoning items for
protocol-correct replay. They are never exposed as UI thoughts or exported by
OpenOcto. Audit transcripts contain actual message text, tool calls, public tool
results and image references, with credentials redacted.

## Information and scoring boundaries

The model prompt is built by an allowlist: RGB camera image, `joint_pos`,
`eef_pos`, `gripper`, public execution feedback and step budget. Arbitrary
`Observation.extra`, simulator reward, evaluator state, object identities and
`Scene.target/metadata` are not forwarded. The frame provider gives the grounding
component only `RGBDFrame`, never the physics model or object table.

Simulator truth is kept in `StepResult.info`/trial metadata for the independent
scorer and operator artifacts. That material is not included in public tool
results. A completed Inspect execution is not automatically task success.
Technical errors, cancellation and safety aborts receive no benchmark verdict.
Sandbox runs remain exploratory with `success=null`; scripted engineering runs
are separately labelled and excluded from live benchmark aggregates.

Tests include exact real-physics budget exhaustion, post-step fault accounting,
prompt/tool-result isolation, native Inspect log secret canaries, usage metering,
configuration blockers and termination categories. Real Rerun smoke evidence is
retained locally in `evidence/rerun-smoke-stats.txt`; its recording contains encoded camera images,
Cartesian actions and robot state and passed `rerun rrd verify`.

Live GPT calls and a scenario's fixed-seed API benchmark require an API key and
explicit spending authorization. Their implementation is not evidence that those
acceptance checks have run.

## External visual assistant mode

Following the user's authorization to use the current assistant session instead
of a paid API, `mode="assistant"` selects `ExternalPolicy`. It does not construct
an API client or invoke the engineering color classifier. An external assistant
must inspect each actual camera image, choose its own target and operation, and
submit the visual command through the local bridge.

`RunControl.bridge_observation()` returns an allowlisted snapshot with a unique
request ID, current RGB dimensions/hash, robot proprioception, public feedback,
instruction, scenario revision/capabilities and remaining physics budget. `RunControl.submit_action(payload)`
accepts exactly one command for that request ID. The dashboard exposes these as
`GET /api/observation` and `POST /api/action`; the RGB frame is served separately.
A command contains `request_id`, `operation`, and a concise `explanation`, plus
`target={bbox,point}` for `pick` or `place`. Supported non-manipulation operations
are `observe`, `status` and `finish`. Old or already consumed request IDs are
rejected. Invalid selections receive a public error and a new request ID without
moving the robot. Pause/cancel interrupts the queue wait.

The queue policy converts accepted commands into the same calibrated RGB-D
grounding, conventional skill and Inspect-approved `ActionChunk` used by API
mode. There is no automatic target ordering, color classifier, complete-sort
command or engineering-policy fallback in this branch.

For the selected scenario's standard instruction, its independent physical scorer
remains available. Edited instructions are exploratory and receive no benchmark score.
External runs have `model="codex-session/external"`, `model_calls=0`,
`http_requests=0`, and their own `external_decisions` and
`external_waiting_seconds`. Waiting is not labelled API inference latency. An
optional `external_operator_model` records the declared external session model,
with explicit provenance that it is not an API response attestation. API token
usage stays unknown, while direct application API expense is zero. These runs
are excluded from the official API benchmark aggregate.
