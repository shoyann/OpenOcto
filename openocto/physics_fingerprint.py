"""Recorded physical identity, separate from source/reporting provenance.

Panda snapshots hash the actual compiled MuJoCo model and explicit live control
and scoring configuration. The implementation scope is intentionally explicit:
world/control/reset, embodiment stepping, RGB-D grounding and independent scoring.
Reporting, UI, recorder callbacks, paths, trial seeds and evolving MjData are not
implementation dependencies here. This is compatibility evidence, not attestation
against a deliberately dishonest scenario implementation.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import platform
import re
import sys
from types import CodeType


SCHEMA = "openocto-physics-v1"
COMPONENTS = ("scenario", "world", "controller", "scorer", "implementation", "runtime")


def validate_digest_manifest(value, *, name_key="name", allow_empty=False) -> dict[str, str]:
    """Validate canonical typed digest rows without treating names as JSON keys."""
    if not isinstance(value, list) or (not value and not allow_empty):
        raise ValueError("Digest manifest must be a nonempty list of typed records")
    result = {}
    names = []
    for row in value:
        if (not isinstance(row, dict) or set(row) != {name_key, "sha256"}
                or not isinstance(row[name_key], str) or not row[name_key].strip()
                or not isinstance(row["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])):
            raise ValueError("Malformed typed digest manifest record")
        name = row[name_key]
        if name in result:
            raise ValueError("Duplicate name in digest manifest")
        names.append(name)
        result[name] = row["sha256"]
    if names != sorted(names):
        raise ValueError("Digest manifest records must be sorted by name")
    return result


def _canonical(value) -> bytes:
    def check(item):
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if isinstance(item, list):
            for child in item:
                check(child)
            return
        if isinstance(item, dict) and all(isinstance(key, str) for key in item):
            for child in item.values():
                check(child)
            return
        raise ValueError("Physics configuration must contain finite JSON data with string keys")
    check(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _validate_configuration(configuration) -> None:
    if not isinstance(configuration, dict) or any(
        not isinstance(configuration.get(key), dict) or not configuration[key] for key in COMPONENTS
    ):
        raise ValueError("Physics fingerprint requires nonempty scenario/world/controller/scorer/implementation/runtime components")
    if any(not isinstance(configuration["scenario"].get(key), str)
           or not configuration["scenario"][key].strip()
           for key in ("id", "revision", "scoring_version")):
        raise ValueError("Physics fingerprint requires scenario identity and scoring version")
    external = configuration["implementation"].get("external_dependencies")
    if external is not None:
        if (not isinstance(external, dict) or set(external) != {"contract_version", "modules", "assets"}
                or type(external["contract_version"]) is not int or external["contract_version"] != 1):
            raise ValueError("Malformed external physical dependency manifest")
        validate_digest_manifest(external["modules"])
        validate_digest_manifest(external["assets"], allow_empty=True)
    _canonical(configuration)


def make_physics_fingerprint(configuration: dict) -> dict:
    """Freeze JSON configuration and hash schema plus payload, never its own hash."""
    _validate_configuration(configuration)
    payload = {"schema": SCHEMA, "configuration": json.loads(_canonical(configuration))}
    return {**payload, "sha256": hashlib.sha256(_canonical(payload)).hexdigest()}


def validate_physics_fingerprint(value) -> str:
    """Validate recorded data without rebuilding or consulting today's scenario."""
    if not isinstance(value, dict) or set(value) != {"schema", "sha256", "configuration"}:
        raise ValueError("Missing or malformed physics fingerprint")
    if value["schema"] != SCHEMA:
        raise ValueError("Unsupported physics fingerprint schema")
    digest = value["sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("Invalid physics fingerprint digest")
    expected = make_physics_fingerprint(value["configuration"])["sha256"]
    if digest != expected:
        raise ValueError("Physics fingerprint digest disagrees with recorded configuration")
    return digest


def _implementation_value(value):
    """Normalize live Python implementation, omitting locations and docstrings."""
    if isinstance(value, CodeType):
        constants = list(value.co_consts)
        # Python reserves a function's first constant for its docstring or None.
        if (constants and isinstance(constants[0], str)
                and value.co_flags & inspect.CO_NEWLOCALS
                and not value.co_name.startswith("<")):
            constants[0] = None
        return {"bytecode": value.co_code.hex(), "constants": [_implementation_value(x) for x in constants],
                "names": list(value.co_names), "locals": list(value.co_varnames),
                "freevars": list(value.co_freevars), "cellvars": list(value.co_cellvars),
                "argcount": value.co_argcount, "posonly": value.co_posonlyargcount,
                "kwonly": value.co_kwonlyargcount, "flags": value.co_flags,
                "exceptiontable": value.co_exceptiontable.hex()}
    if inspect.ismethod(value):
        value = value.__func__
    if inspect.isfunction(value):
        closure = []
        for cell in value.__closure__ or ():
            captured = cell.cell_contents
            # Zero-argument super() captures its owning class. That class's
            # selected methods are fingerprinted separately, not recursively.
            closure.append({"class_reference": captured.__module__ + "." + captured.__qualname__}
                           if inspect.isclass(captured) else _implementation_value(captured))
        return {"function": value.__module__ + "." + value.__qualname__,
                "code": _implementation_value(value.__code__),
                "defaults": _implementation_value(value.__defaults__),
                "kwdefaults": _implementation_value(value.__kwdefaults__),
                "closure": closure}
    if inspect.isclass(value):
        methods = {}
        for name, method in vars(value).items():
            if isinstance(method, (staticmethod, classmethod)):
                method = method.__func__
            if inspect.isfunction(method):
                methods[name] = _implementation_value(method)
        return {"class": value.__module__ + "." + value.__qualname__, "methods": methods}
    if value is Ellipsis:
        return {"python_constant": "ellipsis"}
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, (tuple, list)):
        return [_implementation_value(x) for x in value]
    if isinstance(value, (set, frozenset)):
        return {"set": sorted((_implementation_value(x) for x in value), key=_canonical)}
    if isinstance(value, dict):
        return {key: _implementation_value(child) for key, child in value.items()}
    if isinstance(value, Path):
        # Actual asset content is in the compiled model; installation paths are not physics.
        return {"path": "location-excluded-content-in-model"}
    if is_dataclass(value) and not isinstance(value, type):
        return _implementation_value(asdict(value))
    if hasattr(value, "tolist"):
        return _implementation_value(value.tolist())
    _canonical(value)
    return value


def semantic_implementation_digest(*callables_or_types) -> str:
    """Hash explicitly selected live callables; never recursively scan imports."""
    payload = [_implementation_value(value) for value in callables_or_types]
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _live_constants(callables) -> dict:
    """Capture uppercase globals actually referenced by the selected functions."""
    result = {}
    for fn in callables:
        fn = getattr(fn, "__func__", fn)
        if not inspect.isfunction(fn):
            continue
        codes = [fn.__code__]
        names = set()
        while codes:
            code = codes.pop()
            names.update(code.co_names)
            codes.extend(value for value in code.co_consts if isinstance(value, CodeType))
        for name in sorted(names):
            if name.isupper() and name in fn.__globals__:
                value = fn.__globals__[name]
                # ET is an imported XML module, not a live scene parameter.
                if not inspect.ismodule(value):
                    result[fn.__module__ + "." + name] = _implementation_value(value)
    return result


def panda_configuration(embodiment) -> dict:
    """Read the live Panda model/configuration without advancing the simulation.

    MJB includes compiled geometry, assets, masses, contact/solver parameters,
    joints and actuators. It excludes MjData (layout seed, qpos, contacts, time).
    The buffer is hashed in memory and is not written into experiment artifacts.
    """
    import mujoco
    import numpy as np
    from openocto.evaluation.scoring import ScenarioScorer, classify_outcome
    from openocto.perception.grounding import CameraCalibration, RGBDFrame, VisualTarget, ground_target
    from openocto.worlds.panda import tabletop_root

    world, scenario = embodiment.world, embodiment.scenario
    model = world.model
    buffer = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=buffer)
    model_digest = hashlib.sha256(buffer).hexdigest()
    control_methods = [getattr(world, name) for name in (
        "__init__", "reset", "_reset_objects", "scene_xml", "plan_skill", "step",
        "_validate_physical_constraints", "skill_result", "observe_rgbd", "public_status")]
    # Include inherited implementations even when a scenario overrides a method
    # and delegates to super(), as LAB-002 does for reset and step.
    from openocto.worlds.panda import PandaWorld
    control_methods.extend(getattr(PandaWorld, name) for name in ("__init__", "reset", "step"))
    control_methods.append(tabletop_root)
    embodiment_methods = [getattr(type(embodiment), name) for name in (
        "__init__", "reset", "step", "plan", "_observation")]
    scorer_methods = [world.evaluate, world.stability_metrics, scenario.evaluator, scenario.evaluate,
                      scenario.create_scorer, ScenarioScorer.__init__, ScenarioScorer.__call__, classify_outcome]
    from openocto.worlds.extended_panda import ExtendedPandaWorld, extended_tabletop_root
    from openocto.worlds.perturbations import sample_perturbation
    if isinstance(world, ExtendedPandaWorld):
        control_methods.extend((ExtendedPandaWorld.__init__, PandaWorld.plan_skill,
                                world._interpolate_waypoints, world._apply_physics_perturbation,
                                extended_tabletop_root, sample_perturbation))
        scorer_methods.extend((world.finger_contacts_by_body, ExtendedPandaWorld._gripper_geoms.func))
        scorer_methods.extend(getattr(world, name) for name in (
            "hazard_clearance", "_eval_predicate", "_supported_by", "_geom_contact",
            "_on_pad", "_check_safe_block", "_check_block",
        ) if hasattr(world, name))
    factories = [scenario.world_factory, scenario.embodiment_factory]
    geometry = []
    for i in range(model.ngeom):
        geometry.append({"name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i),
                         "size": model.geom_size[i].tolist(), "friction": model.geom_friction[i].tolist(),
                         "type": int(model.geom_type[i]), "condim": int(model.geom_condim[i]),
                         "solref": model.geom_solref[i].tolist(), "solimp": model.geom_solimp[i].tolist()})
    task_keys = ("cost", "gain", "lm_damping")
    def task_config(task):
        return {"type": type(task).__module__ + "." + type(task).__qualname__,
                **{key: _implementation_value(getattr(task, key)) for key in task_keys},
                **{key: getattr(task, key) for key in ("frame_name", "frame_type") if hasattr(task, key)}}
    packages = ("mujoco", "mink", "numpy", "scipy", "daqp", "qpsolvers", "inspect-robots")
    configuration = {
        "world": {"model_format": "mujoco-mjb-v1", "model_sha256": model_digest,
                  "model_bytes": int(buffer.size), "timestep": float(model.opt.timestep),
                  "geometry": geometry, "body_mass": model.body_mass.tolist()},
        "controller": {"grasp_profile": asdict(world.grasp_profile),
                       "action_low": _implementation_value(world.action_low),
                       "action_high": _implementation_value(world.action_high),
                       "embodiment_action_low": np.asarray(embodiment.info.action_space.low).tolist(),
                       "embodiment_action_high": np.asarray(embodiment.info.action_space.high).tolist(),
                       "world_dt": world.dt, "frame_interval": embodiment.frame_interval,
                       "site_id": int(world._site), "camera_id": int(world._camera),
                       "finger_body_ids": sorted(world._finger_bodies),
                       "robot_body_ids": sorted(world._robot_bodies),
                       "unsafe_arm_body_ids": sorted(world._unsafe_arm_bodies),
                       "frame_task": task_config(world._frame_task), "posture_task": task_config(world._posture_task),
                       "limits": [{"type": type(limit).__module__ + "." + type(limit).__qualname__,
                                   **{key: _implementation_value(getattr(limit, key))
                                      for key in ("indices", "projection_matrix", "lower", "upper", "gain")}}
                                  for limit in world._limits],
                       "constants": _live_constants(control_methods + factories)},
        "scorer": {"object_body_names": list(world.object_body_names),
                   "object_body_ids": list(world._object_ids),
                   "stability_window_samples": world._stability.maxlen,
                   "orientation_window_samples": world._orientation_stability.maxlen,
                   "constants": _live_constants(scorer_methods)},
        "implementation": {"format": "python-code-v1-no-locations-or-docstrings",
                           "world_control_sha256": semantic_implementation_digest(*control_methods),
                           "embodiment_sha256": semantic_implementation_digest(*embodiment_methods),
                           "scorer_sha256": semantic_implementation_digest(*scorer_methods),
                           "factory_sha256": semantic_implementation_digest(*factories),
                           "grounding_sha256": semantic_implementation_digest(
                               ground_target, CameraCalibration.validate, RGBDFrame.validate, VisualTarget.valid_coordinates)},
        "runtime": {"packages": {name: importlib.metadata.version(name) for name in packages},
                    "python": platform.python_version(), "python_implementation": platform.python_implementation(),
                    "machine": platform.machine(), "byteorder": sys.byteorder},
    }

    if isinstance(world, ExtendedPandaWorld):
        configuration["controller"]["place_retreat_height"] = world.place_retreat_height
        if any(cap.operation == "push" for cap in scenario.capabilities):
            configuration["controller"].update(
                push_height=world.push_height, push_approach_backoff=world.push_approach_backoff,
                push_speed=world.push_speed,
            )
        # The layout seed is provenance, not a physical difference at nominal.
        # Retain the full sampled record (including seed) for randomized runs.
        perturbation = dict(world.perturbation)
        if world.perturbation_profile == "nominal":
            perturbation.pop("seed", None)
        configuration["world"]["perturbation"] = perturbation
    return configuration
