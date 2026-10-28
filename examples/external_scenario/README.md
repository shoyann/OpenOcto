# OpenOcto external scenario starter

This is a complete, separately built Python package with its own contact-driven
Panda relocation world, privileged scorer, packaged JSON parameters, and
deterministic engineering policy. It imports the installed `openocto` package;
it does not import repository scripts, tests or another source checkout.

Build and install the core and this package with Python 3.11, then explicitly
select its entry point. Installation alone never activates a scenario.

```bash
uv build
uv build examples/external_scenario
uv pip install dist/openocto-0.3.0-py3-none-any.whl examples/external_scenario/dist/openocto_example_relocation-0.1.0-py3-none-any.whl
openocto plugins
openocto --plugin openocto-example-relocation:relocation validate-scenario external-relocation
MUJOCO_GL=egl openocto --plugin openocto-example-relocation:relocation validate-scenario external-relocation --physics
MUJOCO_GL=egl openocto --plugin openocto-example-relocation:relocation engineering --scenario external-relocation
openocto --plugin openocto-example-relocation:relocation serve --scenario external-relocation
```

The last two physical commands need functioning MuJoCo rendering (EGL for a
headless Linux host). `--physics` is a construction/reset preflight, not evidence
that the task is solvable. `engineering` runs the full real contact/controller
task with Inspect Robots, creates normal verified artifacts and makes no model
API calls. It is not an LLM benchmark result.

To create your own package, copy this folder outside the OpenOcto repository,
rename the distribution/package/entry point/scenario ID, then replace `world.py`,
`scene.json` and the spec. Include every physical/controller/scorer helper module
in `implementation_dependencies` and every extra data asset in
`asset_dependencies`. Keep documentation and reporting code in separate modules.
Update tests and validate the wheel in a fresh environment. See
`docs/external-scenarios.md` in the OpenOcto distribution's source repository for
the full contract and provenance limitations.
