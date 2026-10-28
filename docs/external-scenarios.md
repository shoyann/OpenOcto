# External scenario packages

V0.3 discovers installed Python entry point **metadata** in `openocto.scenarios`.
It only imports a package after an operator explicitly selects its exact
`DISTRIBUTION:ENTRYPOINT`. Installing a package or opening the dashboard does not
automatically trust all installed entry points. These are trusted Python plugins,
not sandboxed code: imports can execute arbitrary Python. Review the package
before enabling it; OpenOcto does not claim to attest a dishonest implementation.

```bash
openocto plugins                           # metadata only; never imports plugins
openocto --plugin example-package:task scenarios
openocto --plugin example-package:task validate-scenario external-task
openocto --plugin example-package:task serve --scenario external-task
# The option is repeatable, before or after the subcommand.
export OPENOCTO_PLUGINS=example-package:task,another-package:other
openocto serve --scenario external-task
```

CLI and `Settings.from_env()` load the explicit allowlist before resolving the
scenario's instruction, seed, budget and timestep defaults. The dashboard uses
that same process registry. HTTP requests can select a registered scenario but
cannot import a module or load an arbitrary entry point. `openocto plugins`
always remains metadata-only, even when the environment allowlist is set.
Python callers load plugins before constructing `Settings` directly:

```python
from openocto.scenarios.plugins import load_scenario_plugins
from openocto.config import Settings

load_scenario_plugins(["example-package:task"])
settings = Settings(scenario_id="external-task", mode="engineering")
```

The loader returns the loaded `ScenarioSpec` tuple. Re-selecting an already
loaded selector is idempotent. Missing packages, ambiguous installed entry
points, conflicting scenario IDs, incompatible contract versions and missing
dependencies fail explicitly. A batch registers all specs or none. Entry points
must export a spec without registering it as an import side effect. Python
imports themselves are not reversible, so a failed batch should be investigated
before restarting the process. There is no fallback to LAB-001 for an invalid
selected plugin.

## Package contract

The complete runnable starter is `examples/external_scenario`. Copy it outside
this repository, rename its distribution, package, entry point and scenario ID,
and replace its world, scorer and policy. Its wheel owns a real contact-driven
Panda world, scorer and packaged JSON scene parameters. It reuses the installed
core's Panda controller, embodiment and Inspect Robots evaluation lifecycle. It
does not import repository scripts or tests.

```toml
[project.entry-points."openocto.scenarios"]
task = "example_package.scenario:SCENARIO"
```

The exported object must be an `openocto.scenarios.ScenarioSpec` with
`contract_version=1`, callable factories/evaluator, and a callable
`physics_configuration_factory`. In addition to the normal spec fields, an
external spec declares:

```python
implementation_dependencies=(
    "example_package", "example_package.scenario", "example_package.world",
    "example_package.controller_helpers", "example_package.scoring_helpers",
)
asset_dependencies=("example_package:scene.json",)
```

Declare every module that can affect world construction/reset/stepping, physical
parameters, controllers, grounding and scoring, including imported helper modules
and intermediate superclass implementations. Python source must be available
for these modules. The loader requires the entry point and callback modules,
package initializers, and statically imported sibling modules. At capture time,
the complete external world and embodiment MRO must also be declared. Authors
are responsible for declaring dynamic imports and helpers from other external
packages; a manifest is not a universal Python dependency tracer. Existing core
runtime/controller code remains covered by the core snapshot. A custom backend
must supply an equivalent complete snapshot and its own runtime dependency
identities; importing a library is not evidence of a valid physics snapshot.

Use package-relative `package:resource/path` descriptors for external data assets.
Paths cannot be absolute or traverse a parent directory. Load resources with
`importlib.resources`, not paths relative to the working directory. The physics
provider must return nonempty `world`, `controller`, `scorer`, `implementation`
and `runtime` JSON components; `ScenarioSpec` supplies the registered scenario
identity. The shared Panda provider captures the actual compiled MuJoCo model,
controller settings, selected live implementations and scoring constants.

Keep reporting/UI helpers in separate modules outside the physical dependency
manifest. Within a declared module, comments, docstrings, line positions and
formatting do not change its semantic digest. `ScenarioSpec` presentation-only
keywords (`name`, `description`, `score_description`,
`requirements`, `safety_constraints`) are excluded. Instruction, protocol,
physical constants and implementations remain included. Policy guidance and
capability descriptions are operational model/operator instructions and remain
included as well. Other code in a declared
module, including a colocated engineering policy, is conservatively part of that
module's identity. Do not put unrelated reporting functions in a physical module.

## Validation and recorded evidence

`validate-scenario ID` checks the static contract, dependency/resource availability
and resolved settings. It does not create a robot or claim the task can succeed.
`validate-scenario ID --physics` constructs and resets the actual embodiment,
captures its normal camera observation and measured physics fingerprint, then
closes it. This requires working rendering (for example `MUJOCO_GL=egl` on a
headless Linux machine). It is labeled `physical_preflight_not_task_trial` and
makes no model calls. `engineering --scenario ID` executes the full deterministic
task through the regular controller and recorder; its success is engineering
evidence, never an LLM benchmark result.

Each run's `provenance.external_scenario` records the distribution/version/entry
point, exact installed distribution file digests, exact declared source hashes,
semantic implementation hashes, and external asset hashes. Generated bytecode
and launchers outside the distribution root are excluded. Editable packages may
only list metadata in their installed file record; their declared physical source
files are still explicitly fingerprinted. Use wheels for release evidence.

Digest manifests are sorted lists of typed records: distribution files use
`{"path": "package/secrets.py", "sha256": "..."}`; module/source/asset manifests
use `{"name": "package.module", "sha256": "..."}`. Validators reject malformed,
unsorted or duplicate-name records. Names remain values rather than arbitrary
JSON keys, so legitimate filenames such as `secrets.py` or `credentials.json`
survive the recorder's unchanged credential-redaction rules. External Panda
constant names likewise use typed `{name, value}` records; built-in snapshot
formats remain unchanged. Actual credential fields are still redacted.

The physical snapshot embeds the semantic module and asset digest manifest as
`implementation.external_dependencies`. It also captures declared live Python
functions/classes and referenced live constants, including runtime replacements
of helpers. Source changes to report-only modules remain visible in provenance
without changing physical compatibility. Core built-in fingerprints keep their
existing structure; historical LAB-001 records remain readable and retain their
existing weaker full-source compatibility basis.

Artifact verification and both aggregators cross-check external provenance against
the recorded physical manifest without importing today's installed package. An
executed external run with missing or inconsistent dependency evidence cannot be
pooled. Changes to friction, dimensions, helpers, controller or scoring semantics
invalidate compatibility even under an unchanged declared scenario ID/revision.

For release acceptance, `scripts/accept_distribution.py` creates a fresh virtual
environment, installs exact locked dependencies and separately built core/example
wheels, changes to an isolated working directory, and runs the installed Python
with `-I` so the checkout and working directory cannot supply imports. It then
runs static/physical preflight plus complete engineering tasks. The release report records its actual
results; the existence of the starter or unit tests alone is not installation or
task-success evidence.
