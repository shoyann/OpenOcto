"""Explicit, trusted Python entry points; discovery never imports plugin code.

This is a startup integration boundary, not a sandbox. Package authors declare
the modules/assets that affect physics; raw distribution provenance is recorded
separately so documentation and reporting edits do not change compatibility.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
from importlib import metadata, resources
import inspect
import os
from pathlib import PurePosixPath
import re
import sys
from typing import Iterable

from .base import ScenarioSpec

ENTRY_POINT_GROUP = "openocto.scenarios"
CONTRACT_VERSION = 1
_LOADED: dict[str, tuple[ScenarioSpec, object, object]] = {}


class ScenarioPluginError(ValueError):
    """An explicitly selected plugin cannot safely satisfy the contract."""


def _distribution_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _entries():
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        for entry in distribution.entry_points:
            if entry.group == ENTRY_POINT_GROUP:
                yield f"{_distribution_name(name)}:{entry.name}", distribution, entry


def available_scenario_plugins() -> list[dict]:
    """Read installed metadata only, including unselected/untrusted packages."""
    return sorted(({
        "selector": selector, "distribution": distribution.metadata["Name"],
        "version": distribution.version, "entry_point": entry.name,
        "value": entry.value,
        "loaded": selector in _LOADED,
    } for selector, distribution, entry in _entries()), key=lambda row: row["selector"])


def environment_plugin_selectors() -> tuple[str, ...]:
    return tuple(value.strip() for value in os.getenv("OPENOCTO_PLUGINS", "").split(",") if value.strip())


def _selector(value: str) -> str:
    parts = value.split(":")
    if len(parts) != 2 or not all(parts) or any(part != part.strip() for part in parts):
        raise ScenarioPluginError("Plugin selector must be DISTRIBUTION:ENTRYPOINT")
    return f"{_distribution_name(parts[0])}:{parts[1]}"


class _WithoutDocstrings(ast.NodeTransformer):
    def __init__(self, scenario_names):
        self.scenario_names = scenario_names

    def visit_Call(self, node):
        node = self.generic_visit(node)
        is_spec = (isinstance(node.func, ast.Name) and node.func.id in self.scenario_names
                   or isinstance(node.func, ast.Attribute) and node.func.attr == "ScenarioSpec")
        if is_spec:
            presentation = {"name", "description", "score_description",
                            "requirements", "safety_constraints"}
            node.keywords = [keyword for keyword in node.keywords if keyword.arg not in presentation]
        return node

    def generic_visit(self, node):
        node = super().generic_visit(node)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body = node.body[1:]
        return node


def _module_content(name: str) -> tuple[str, str]:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", name):
        raise ScenarioPluginError(f"Invalid implementation dependency: {name!r}")
    module = importlib.import_module(name)
    try:
        source = inspect.getsource(module)
    except (OSError, TypeError) as exc:
        raise ScenarioPluginError(f"Implementation dependency {name} must have inspectable Python source") from exc
    tree = _WithoutDocstrings({name for name, value in vars(module).items() if value is ScenarioSpec}).visit(ast.parse(source))
    semantic = ast.dump(tree, annotate_fields=True, include_attributes=False).encode()
    # Also capture the live declared implementations. This catches runtime
    # replacement of a helper while retaining source/line/docstring independence.
    from openocto.physics_fingerprint import semantic_implementation_digest, _live_constants
    declared = [node.name for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    implementations = [vars(module)[name] for name in declared]
    functions = [value for value in implementations if inspect.isfunction(value)]
    for value in implementations:
        if inspect.isclass(value):
            functions.extend(member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
                             for member in vars(value).values())
    live = semantic_implementation_digest(*implementations, _live_constants(functions))
    combined = semantic + b"\0" + live.encode()
    return hashlib.sha256(combined).hexdigest(), hashlib.sha256(source.encode()).hexdigest()


def _asset_content(descriptor: str) -> str:
    if not isinstance(descriptor, str) or descriptor.count(":") != 1:
        raise ScenarioPluginError("Asset dependencies must be package:relative/resource")
    package, name = descriptor.split(":")
    relative = PurePosixPath(name)
    if not package or not name or relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ScenarioPluginError(f"Invalid asset dependency: {descriptor}")
    try:
        data = resources.files(package).joinpath(*relative.parts).read_bytes()
    except (ImportError, OSError, TypeError) as exc:
        raise ScenarioPluginError(f"Cannot read asset dependency: {descriptor}") from exc
    return hashlib.sha256(data).hexdigest()


def _validate_spec(spec: ScenarioSpec, entry) -> None:
    if not isinstance(spec, ScenarioSpec):
        raise ScenarioPluginError("Entry point must export a ScenarioSpec object")
    if type(spec.contract_version) is not int or spec.contract_version != CONTRACT_VERSION:
        raise ScenarioPluginError(f"Unsupported scenario contract_version {spec.contract_version!r}; expected {CONTRACT_VERSION}")
    if not callable(spec.physics_configuration_factory):
        raise ScenarioPluginError(f"External scenario {spec.id} requires a physics_configuration_factory")
    if not isinstance(spec.implementation_dependencies, tuple) or not spec.implementation_dependencies:
        raise ScenarioPluginError(f"External scenario {spec.id} requires explicit implementation_dependencies")
    if not isinstance(spec.asset_dependencies, tuple):
        raise ScenarioPluginError("asset_dependencies must be a tuple")
    required = {entry.module}
    package_root = entry.module.split(".")[0]
    # Package initializers and statically imported sibling helpers can execute
    # before a factory is called. Require the physical manifest's local import
    # closure, including imports inside function bodies.
    for name in spec.implementation_dependencies:
        module = importlib.import_module(name)
        parts = name.split(".")
        if parts[0] == package_root:
            required.update(".".join(parts[:index]) for index in range(1, len(parts)))
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            candidates = []
            if isinstance(node, ast.Import):
                candidates = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = importlib.util.resolve_name("." * node.level + (node.module or ""), module.__package__) if node.level else node.module
                if base:
                    candidates = [base]
                    for alias in node.names:
                        candidate = f"{base}.{alias.name}"
                        if candidate.split(".")[0] == package_root:
                            try:
                                if importlib.util.find_spec(candidate) is not None:
                                    candidates.append(candidate)
                            except (ModuleNotFoundError, ValueError):
                                pass
            required.update(candidate for candidate in candidates
                            if candidate.split(".")[0] == package_root)
    for callback in (spec.world_factory, spec.embodiment_factory, spec.evaluator, spec.physics_configuration_factory):
        module = getattr(callback, "__module__", "")
        if module and not module.startswith("openocto."):
            required.add(module)
    missing = required - set(spec.implementation_dependencies)
    if missing:
        raise ScenarioPluginError(f"Undeclared implementation modules: {', '.join(sorted(missing))}")
    for module in spec.implementation_dependencies:
        _module_content(module)
    for asset in spec.asset_dependencies:
        _asset_content(asset)


def load_scenario_plugins(selectors: Iterable[str]) -> tuple[ScenarioSpec, ...]:
    """Load only exact allowlisted entry points, then atomically register specs.

    Import side effects outside our registry cannot be rolled back. Only install
    and select packages whose Python code you trust.
    """
    from . import _SCENARIOS, _load_builtins
    _load_builtins()
    wanted = tuple(dict.fromkeys(_selector(value) for value in selectors))
    entries: dict[str, list] = {}
    for selector, distribution, entry in _entries():
        entries.setdefault(selector, []).append((distribution, entry))
    before = dict(_SCENARIOS)
    pending = {}
    try:
        for selector in wanted:
            if selector in _LOADED:
                continue
            matches = entries.get(selector, [])
            if not matches:
                raise ScenarioPluginError(f"Selected scenario plugin is not installed: {selector}")
            if len(matches) != 1:
                raise ScenarioPluginError(f"Ambiguous installed scenario entry point: {selector}")
            distribution, entry = matches[0]
            spec = entry.load()
            _validate_spec(spec, entry)
            if _SCENARIOS != before:
                raise ScenarioPluginError("Entry points must export a ScenarioSpec without registering it during import")
            if spec.id in before or any(spec.id == item[0].id for item in pending.values()):
                raise ScenarioPluginError(f"Scenario already registered: {spec.id}")
            pending[selector] = (spec, distribution, entry)
    except Exception as exc:
        _SCENARIOS.clear()
        _SCENARIOS.update(before)
        if isinstance(exc, ScenarioPluginError):
            raise
        raise ScenarioPluginError(f"Cannot load selected scenario plugin: {exc}") from exc
    _SCENARIOS.update({item[0].id: item[0] for item in pending.values()})
    _LOADED.update(pending)
    return tuple(_LOADED[selector][0] for selector in wanted)


def _source(scenario_id: str):
    return next(((selector, *item) for selector, item in _LOADED.items() if item[0].id == scenario_id), None)


def _digest_rows(values: dict[str, str], name_key="name") -> list[dict[str, str]]:
    return [{name_key: name, "sha256": values[name]} for name in sorted(values)]


def scenario_plugin_provenance(scenario_id: str) -> dict | None:
    source = _source(scenario_id)
    if source is None:
        return None
    selector, spec, distribution, entry = source
    files = {}
    for relative in distribution.files or ():
        name = str(relative).replace("\\", "/")
        # Ignore generated launchers and bytecode, retaining package data and metadata.
        if ".." in PurePosixPath(name).parts or "__pycache__" in name or name.endswith(".pyc"):
            continue
        path = distribution.locate_file(relative)
        if path.is_file():
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    content = {name: _module_content(name) for name in sorted(set(spec.implementation_dependencies))}
    modules = {name: pair[1] for name, pair in content.items()}
    assets = {name: _asset_content(name) for name in sorted(set(spec.asset_dependencies))}
    return {"selector": selector, "distribution": distribution.metadata["Name"],
            "version": distribution.version, "entry_point": entry.value,
            "contract_version": spec.contract_version,
            "distribution_files": _digest_rows(files, "path"),
            "implementation_source_sha256": _digest_rows(modules),
            "implementation_semantic_sha256": _digest_rows({name: pair[0] for name, pair in content.items()}),
            "assets_sha256": _digest_rows(assets)}


def external_physics_dependencies(spec: ScenarioSpec, embodiment) -> dict | None:
    source = _source(spec.id)
    if source is None:
        return None
    _, registered, distribution, _ = source
    if registered is not spec:
        raise ScenarioPluginError("External scenario identity no longer matches the registered spec")
    # A subclass may call super() through several external implementations. All
    # of those modules must be declared, not just the final override's source.
    required = set()
    for obj in (embodiment, getattr(embodiment, "world", None)):
        if obj is not None:
            required.update(cls.__module__ for cls in type(obj).__mro__
                            if cls.__module__.split(".")[0] not in sys.stdlib_module_names
                            and not cls.__module__.startswith(("openocto.", "inspect_robots.")))
    missing = required - set(spec.implementation_dependencies)
    if missing:
        raise ScenarioPluginError(f"Undeclared embodiment/world implementation modules: {', '.join(sorted(missing))}")
    return {"contract_version": CONTRACT_VERSION,
            "modules": _digest_rows({name: _module_content(name)[0] for name in set(spec.implementation_dependencies)}),
            "assets": _digest_rows({name: _asset_content(name) for name in set(spec.asset_dependencies)})}
