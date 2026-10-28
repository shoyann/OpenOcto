"""Opt-in installed metadata fixtures and real external MuJoCo configurations.

The distribution fixture models installed metadata; clean wheel installation and
full physical execution are additionally exercised by accept_distribution.py.
"""
from dataclasses import replace
from importlib import metadata
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import pytest

from openocto import cli
from openocto.config import Settings
from openocto.provenance import content_fingerprints
from openocto.scenarios import get_scenario
from openocto.scenarios import plugins

SELECTOR = "openocto-example-relocation:relocation"
SCENARIO_ID = "external-relocation"
PACKAGE = "openocto_example_relocation"


@pytest.fixture
def installed_plugin(tmp_path, monkeypatch):
    import openocto.scenarios as registry
    before = dict(registry._SCENARIOS)
    loaded = dict(plugins._LOADED)
    source = Path(__file__).resolve().parents[1] / "examples/external_scenario/src" / PACKAGE
    shutil.copytree(source, tmp_path / PACKAGE)
    (tmp_path / PACKAGE / "reporting.py").write_text("TITLE = 'Example report'\n")
    info = tmp_path / "openocto_example_relocation-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: openocto-example-relocation\nVersion: 0.1.0\n")
    (info / "entry_points.txt").write_text("[openocto.scenarios]\nrelocation = openocto_example_relocation.scenario:SCENARIO\n")
    (info / "RECORD").write_text("\n".join(str(path.relative_to(tmp_path)) + ",," for path in tmp_path.rglob("*") if path.is_file()))
    dist = metadata.PathDistribution(info)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(plugins.metadata, "distributions", lambda: [dist])
    monkeypatch.delenv("OPENOCTO_PLUGINS", raising=False)
    yield tmp_path, dist
    registry._SCENARIOS.clear()
    registry._SCENARIOS.update(before)
    plugins._LOADED.clear()
    plugins._LOADED.update(loaded)
    for name in list(sys.modules):
        if name == PACKAGE or name.startswith(PACKAGE + "."):
            del sys.modules[name]


def test_metadata_discovery_does_not_execute_installed_plugin(installed_plugin, monkeypatch, capsys):
    assert PACKAGE not in sys.modules
    assert plugins.available_scenario_plugins()[0]["selector"] == SELECTOR
    monkeypatch.setenv("OPENOCTO_PLUGINS", SELECTOR)
    monkeypatch.setattr("sys.argv", ["openocto", "plugins"])
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)[0]["loaded"] is False
    assert PACKAGE not in sys.modules
    with pytest.raises(ValueError, match="Unknown scenario"):
        Settings(scenario_id=SCENARIO_ID)


def test_opt_in_precedes_settings_and_exposes_same_registry(installed_plugin, monkeypatch):
    monkeypatch.setenv("OPENOCTO_PLUGINS", SELECTOR)
    monkeypatch.setenv("OPENOCTO_SCENARIO", SCENARIO_ID)
    settings = Settings.from_env()
    scenario = get_scenario(SCENARIO_ID)
    assert (settings.seed, settings.instruction, settings.control_step_budget) == (4000, scenario.instruction, 12000)
    assert settings.physics_dt == scenario.physics_dt
    assert plugins.load_scenario_plugins([SELECTOR, SELECTOR]) == (scenario,)
    assert scenario.public_dict()["supported_modes"] == ["benchmark", "sandbox", "assistant", "engineering"]
    provenance = content_fingerprints(scenario)["external_scenario"]
    assert provenance["version"] == "0.1.0"
    assert f"{PACKAGE}:scene.json" in {row["name"] for row in provenance["assets_sha256"]}
    assert f"{PACKAGE}/reporting.py" in {row["path"] for row in provenance["distribution_files"]}


def test_cli_accepts_plugin_on_either_side_of_command(installed_plugin, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["openocto", "--plugin", SELECTOR, "validate-scenario", SCENARIO_ID,
                                    "--plugin", SELECTOR])
    assert cli.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["validation"] == "static_contract"
    assert result["resolved_settings"]["allow_paid_api"] is False
    assert result["scenario"]["id"] == SCENARIO_ID


@pytest.mark.parametrize("change,match", [
    ({"id": "lab001"}, "already registered"),
    ({"contract_version": 2}, "contract_version"),
    ({"physics_configuration_factory": None}, "physics_configuration_factory"),
    ({"implementation_dependencies": ()}, "implementation_dependencies"),
    ({"implementation_dependencies": (PACKAGE + ".scenario",)}, "Undeclared implementation"),
    ({"asset_dependencies": (PACKAGE + ":../secrets",)}, "Invalid asset"),
])
def test_invalid_contracts_fail_without_partial_registration(installed_plugin, monkeypatch, change, match):
    import openocto.scenarios as registry
    from openocto_example_relocation.scenario import SCENARIO
    before = dict(registry._SCENARIOS)
    monkeypatch.setattr(metadata.EntryPoint, "load", lambda self: replace(SCENARIO, **change))
    with pytest.raises(plugins.ScenarioPluginError, match=match):
        plugins.load_scenario_plugins([SELECTOR])
    assert registry._SCENARIOS == before
    assert not plugins._LOADED


def test_missing_and_duplicate_entry_points_fail_explicitly(installed_plugin, monkeypatch):
    with pytest.raises(plugins.ScenarioPluginError, match="not installed"):
        plugins.load_scenario_plugins(["missing:scenario"])
    _, dist = installed_plugin
    monkeypatch.setattr(plugins.metadata, "distributions", lambda: [dist, dist])
    with pytest.raises(plugins.ScenarioPluginError, match="Ambiguous"):
        plugins.load_scenario_plugins([SELECTOR])


def test_failed_batch_rolls_back_successfully_loaded_first_plugin(installed_plugin):
    with pytest.raises(plugins.ScenarioPluginError, match="not installed"):
        plugins.load_scenario_plugins([SELECTOR, "missing:scenario"])
    with pytest.raises(ValueError, match="Unknown scenario"):
        get_scenario(SCENARIO_ID)
    assert not plugins._LOADED


def test_external_manifest_distinguishes_helpers_assets_and_reporting(installed_plugin):
    root, _ = installed_plugin
    scenario, = plugins.load_scenario_plugins([SELECTOR])
    body = SimpleNamespace()
    # No world exists in this narrow dependency digest test.
    before = plugins.external_physics_dependencies(scenario, body)
    provenance = plugins.scenario_plugin_provenance(scenario.id)
    (root / PACKAGE / "reporting.py").write_text("TITLE = 'A new report'\n")
    assert plugins.external_physics_dependencies(scenario, body) == before
    assert plugins.scenario_plugin_provenance(scenario.id) != provenance
    spec_path = root / PACKAGE / "scenario.py"
    spec_path.write_text(spec_path.read_text().replace("External example / Block Relocation", "A better display name")
                         .replace("An independently installed package owns this physical world, parameters and scorer.",
                                  "A clearer description for the dashboard."))
    assert plugins.external_physics_dependencies(scenario, body) == before
    path = root / PACKAGE / "world.py"
    original = path.read_text()
    path.write_text(original + "\n# Comment and formatting do not alter physical semantics.\n")
    assert plugins.external_physics_dependencies(scenario, body) == before
    path.write_text(original.replace("displacement > 0.05", "displacement > 0.06"))
    assert plugins.external_physics_dependencies(scenario, body) != before
    path.write_text(original)
    asset = root / PACKAGE / "scene.json"
    asset.write_text(asset.read_text().replace("1.3", "1.4"))
    assert plugins.external_physics_dependencies(scenario, body) != before


@pytest.mark.parametrize("field", ["friction", "size"])
@pytest.mark.parametrize("mode", ["benchmark", "assistant"])
def test_external_same_revision_changed_actual_physics_cannot_pool(installed_plugin, tmp_path, field, mode):
    from openocto.embodiments import MujocoEmbodiment
    from openocto.reporting import aggregate_runs, aggregate_external_runs
    from _physics_fixtures import fingerprint_fields
    from test_scenario_reporting import recorded_fixture
    scenario, = plugins.load_scenario_plugins([SELECTOR])
    settings = Settings(scenario_id=scenario.id, mode="engineering")
    with scenario.create_world(settings, render=False) as world:
        body = MujocoEmbodiment(settings, world=world, scenario=scenario)
        before = scenario.capture_physics_fingerprint(body)
        getattr(world.model.geom("block_body"), field)[0] *= 1.2
        after = scenario.capture_physics_fingerprint(body)
    assert before["configuration"]["scenario"] == after["configuration"]["scenario"]
    assert before["sha256"] != after["sha256"]
    paths = [recorded_fixture(tmp_path / "runs", scenario.id, seed, mode=mode,
                              change=lambda row, fp=fp: row.update({**fingerprint_fields(fp),
                                                                   "provenance": content_fingerprints(scenario)}))
             for seed, fp in ((4000, before), (4001, after))]
    aggregate = aggregate_runs if mode == "benchmark" else aggregate_external_runs
    summary = aggregate(paths, tmp_path / "summary")
    assert summary["homogeneous_physics_configuration"] is False
    assert summary["successes"] is None


def test_external_mro_requires_intermediate_world_implementation(installed_plugin):
    scenario, = plugins.load_scenario_plugins([SELECTOR])
    intermediate = type("IntermediateWorld", (), {"__module__": "undeclared_helper"})
    world = type("World", (intermediate,), {"__module__": PACKAGE + ".world"})()
    with pytest.raises(plugins.ScenarioPluginError, match="undeclared_helper"):
        plugins.external_physics_dependencies(scenario, SimpleNamespace(world=world))


def test_live_helper_replacement_changes_dependency_identity(installed_plugin, monkeypatch):
    scenario, = plugins.load_scenario_plugins([SELECTOR])
    from openocto_example_relocation import world
    before = plugins.external_physics_dependencies(scenario, SimpleNamespace())
    monkeypatch.setattr(world, "_scene_xml", lambda width, height, timestep: "changed implementation")
    assert plugins.external_physics_dependencies(scenario, SimpleNamespace()) != before


@pytest.mark.parametrize("old,new", [
    ("Use the visible flat top for pick and the interior of the pad for place.", "Use a different action strategy."),
    ("Pick the red rectangular block at the centre of its flat top.", "Pick a different visible target."),
])
def test_effective_guidance_and_capability_instruction_edits_change_identity(installed_plugin, old, new):
    root, _ = installed_plugin
    scenario, = plugins.load_scenario_plugins([SELECTOR])
    before = plugins.external_physics_dependencies(scenario, SimpleNamespace())
    path = root / PACKAGE / "scenario.py"
    original = path.read_text()
    assert old in original
    path.write_text(original.replace(old, new))
    assert plugins.external_physics_dependencies(scenario, SimpleNamespace()) != before


@pytest.mark.parametrize("change", ["missing", "wrong_assets", "wrong_modules"])
def test_recorded_external_provenance_cannot_bypass_dependency_validation(installed_plugin, tmp_path, change):
    from openocto.reporting import verify_run
    from openocto.reporting.protocol import physics_compatibility
    from openocto.physics_fingerprint import make_physics_fingerprint
    from _physics_fixtures import fingerprint_fields, fingerprint_fixture
    from test_scenario_reporting import recorded_fixture
    scenario, = plugins.load_scenario_plugins([SELECTOR])
    provenance = content_fingerprints(scenario)
    fp = fingerprint_fixture(scenario.id, scenario.revision, scenario.scoring_version)
    deps = plugins.external_physics_dependencies(scenario, SimpleNamespace())
    fp["configuration"]["implementation"]["external_dependencies"] = deps
    if change == "missing":
        del fp["configuration"]["implementation"]["external_dependencies"]
    elif change == "wrong_assets":
        deps["assets"][0]["sha256"] = "a" * 64
    else:
        deps["modules"][0]["sha256"] = "a" * 64
    fp = make_physics_fingerprint(fp["configuration"])
    path = recorded_fixture(tmp_path / "runs", scenario.id, 4000,
                            change=lambda row: row.update({**fingerprint_fields(fp), "provenance": provenance}))
    with pytest.raises(ValueError, match="External"):
        verify_run(path)
    record = json.loads((path / "result.json").read_text())
    assert physics_compatibility([record])["homogeneous_physics_configuration"] is False


@pytest.mark.parametrize("component,value", [
    ("configuration", []), ("configuration", None),
    ("implementation", []), ("implementation", None),
])
def test_malformed_physics_containers_are_rejected_without_attribute_errors(tmp_path, component, value):
    from openocto.reporting import aggregate_external_runs, aggregate_runs, verify_run
    from openocto.reporting.protocol import physics_compatibility
    from test_scenario_reporting import recorded_fixture

    def corrupt(row):
        fingerprint = row["physics_fingerprint"]
        if component == "configuration":
            fingerprint[component] = value
        else:
            fingerprint["configuration"][component] = value

    path = recorded_fixture(tmp_path / "runs", "lab002", 2000, mode="assistant", change=corrupt)
    with pytest.raises(ValueError, match="Malformed physics fingerprint"):
        verify_run(path)
    with pytest.raises(ValueError, match="Malformed physics fingerprint"):
        aggregate_runs([path], tmp_path / "official")
    summary = aggregate_external_runs([path], tmp_path / "external")
    assert len(summary["invalid_artifacts"]) == 1
    assert summary["successes"] is None
    record = json.loads((path / "result.json").read_text())
    compatibility = physics_compatibility([record])
    assert compatibility["homogeneous_physics_configuration"] is False
    assert "Malformed physics fingerprint" in compatibility["physics_validation_issues"][0]


def test_secret_named_package_files_and_modules_survive_normal_recording(installed_plugin, tmp_path):
    """Names are metadata values; actual credential fields are still redacted."""
    from openocto.embodiments import MujocoEmbodiment
    from openocto.reporting import RunRecorder, verify_run
    from openocto.reporting.recorder import sanitize
    from _physics_fixtures import fingerprint_fields

    root, dist = installed_plugin
    package = root / PACKAGE
    (package / "world.py").rename(package / "secrets.py")
    (package / "scene.json").rename(package / "credentials.json")
    world_path = package / "secrets.py"
    world_path.write_text(world_path.read_text().replace("scene.json", "credentials.json"))
    spec_path = package / "scenario.py"
    spec_path.write_text(spec_path.read_text().replace("from .world import", "from .secrets import")
                         .replace(PACKAGE + ".world", PACKAGE + ".secrets")
                         .replace("scene.json", "credentials.json"))
    record_path = root / "openocto_example_relocation-0.1.0.dist-info/RECORD"
    record_path.write_text("\n".join(str(path.relative_to(root)) + ",,"
                                      for path in root.rglob("*") if path.is_file()))
    scenario, = plugins.load_scenario_plugins([SELECTOR])
    settings = Settings(scenario_id=scenario.id, mode="engineering")
    with scenario.create_world(settings, render=False) as world:
        body = MujocoEmbodiment(settings, world=world, scenario=scenario)
        fingerprint = scenario.capture_physics_fingerprint(body)
    provenance = content_fingerprints(scenario)
    external = provenance["external_scenario"]
    assert any(row["path"].endswith("/secrets.py") for row in external["distribution_files"])
    assert any(row["name"].endswith(".secrets") for row in external["implementation_semantic_sha256"])
    assert any(row["name"].endswith(":credentials.json") for row in external["assets_sha256"])
    assert sanitize(fingerprint) == fingerprint
    assert sanitize(provenance) == provenance
    recorder = RunRecorder(tmp_path / "runs", {**settings.public_dict(), "provenance": provenance})
    recorder.record_physics_fingerprint(fingerprint)
    recorder.finish({**recorder.config, **fingerprint_fields(fingerprint),
                     "status": "task_failure", "success": False, "control_steps": 0,
                     "fixture": "unexecuted recorder regression, not physical trial evidence"})
    assert verify_run(recorder.path)["valid"]
    assert sanitize({"api_key": "a" * 64, "password": "ordinary-test-value"}) == {
        "api_key": "[REDACTED]", "password": "[REDACTED]",
    }


@pytest.mark.parametrize("key", ["distribution_files", "implementation_source_sha256",
                                 "implementation_semantic_sha256", "assets_sha256"])
def test_external_provenance_rejects_duplicate_digest_names(installed_plugin, key):
    from openocto.reporting.protocol import validate_external_provenance
    scenario, = plugins.load_scenario_plugins([SELECTOR])
    provenance = content_fingerprints(scenario)
    rows = provenance["external_scenario"][key]
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="Duplicate"):
        validate_external_provenance({"provenance": provenance})


@pytest.mark.parametrize("group", ["modules", "assets"])
def test_physics_dependency_manifest_rejects_duplicate_digest_names(installed_plugin, group):
    from openocto.physics_fingerprint import make_physics_fingerprint
    from _physics_fixtures import fingerprint_fixture
    scenario, = plugins.load_scenario_plugins([SELECTOR])
    dependencies = plugins.external_physics_dependencies(scenario, SimpleNamespace())
    dependencies[group].append(dict(dependencies[group][0]))
    fingerprint = fingerprint_fixture(scenario.id, scenario.revision, scenario.scoring_version)
    fingerprint["configuration"]["implementation"]["external_dependencies"] = dependencies
    with pytest.raises(ValueError, match="Duplicate"):
        make_physics_fingerprint(fingerprint["configuration"])


@pytest.mark.parametrize("rows", [
    {"pkg.module": "a" * 64},
    [{"name": "pkg.module", "sha256": "not-a-digest"}],
    [{"name": "pkg.module", "sha256": "a" * 64, "unexpected": True}],
    [{"name": "pkg.z", "sha256": "a" * 64}, {"name": "pkg.a", "sha256": "b" * 64}],
])
def test_digest_manifest_requires_canonical_typed_records(rows):
    from openocto.physics_fingerprint import validate_digest_manifest
    with pytest.raises(ValueError):
        validate_digest_manifest(rows)
