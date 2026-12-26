"""Declarative 3D Scene Compiler, MJCF Panda Mounter, and Independent Predicate Evaluator.

Enables running the Franka Panda arm and any LLM/VLM/MCP/VLA policy inside arbitrary
realistic 3D environments defined by:
  1. Declarative `openocto-scene-v1` JSON blueprints (with .obj/.stl/.glb/.gltf meshes + PBR textures)
  2. Arbitrary external MuJoCo MJCF `.xml` scenes (auto-mounting Franka Panda via MuJoCo 3.3 MjSpec)
  3. One-click auto-wrapped raw 3D asset files (.glb, .gltf, .obj, .stl)

Zero Python required to define realistic scenes and independent physical predicates;
every mesh, texture, and predicate is sealed into the run's physics_fingerprint.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Literal, Sequence
import xml.etree.ElementTree as ET

import mink
import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from openocto.agents.contracts import Capability
from openocto.agents.extended_engineering import _BaseExtendedEngineeringPolicy, segment_color_regions
from openocto.perception import ground_target
from openocto.scenarios.base import ScenarioSpec
from openocto.scenarios.panda import REQUIREMENTS, SAFETY, embodiment, evaluate
from openocto.scenes.materials import SURFACE_MATERIALS, generate_preset_mesh, generate_texture
from openocto.scenes.mesh_io import SUPPORTED_MESH_EXTENSIONS, prepare_mesh_for_mujoco
from openocto.worlds.extended_panda import ExtendedPandaWorld, add_hazard_volume, extended_tabletop_root
from openocto.worlds.panda import ASSETS as PANDA_ASSETS, GraspProfile
from openocto.worlds.perturbations import PERTURBATION_PROFILES, look_at_quat, sample_perturbation

SCENE_SCHEMA = "openocto-scene-v1"
ASSET_CACHE_DIR = Path(__file__).parent / "_generated_assets"


class EnvironmentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    surface_material: str = "oak_wood"
    surface_texture: str | None = None
    table_size: tuple[float, float, float] = (0.54, 0.42, 0.035)
    backsplash: bool = True
    backsplash_rgba: tuple[float, float, float, float] = (0.86, 0.88, 0.90, 1.0)
    skybox: Literal["studio_warm", "studio_cool", "lab_bright", "industrial"] = "studio_warm"
    reflectance: float = Field(default=0.06, ge=0.0, le=0.5)


class ZoneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    center: tuple[float, float]
    half_size: tuple[float, float] = (0.075, 0.075)
    top_z: float = Field(default=0.010, ge=0.001, le=0.05)
    rgba: tuple[float, float, float, float] = (0.05, 0.35, 0.85, 1.0)
    kind: Literal["target", "hazard", "staging"] = "target"
    flush: bool = False
    exclusion_z_max: float = Field(default=0.30, gt=0, allow_inf_nan=False)


class StaticPropSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    shape: Literal["box", "cylinder", "mesh", "preset"] = "box"
    mesh_path: str | None = None
    preset: str | None = None
    target_size_m: float | None = Field(default=None, gt=0.005, le=1.5)
    scale: float | None = Field(default=None, gt=0.0001, le=100.0)
    size: tuple[float, float, float] = (0.08, 0.08, 0.01)
    pos: tuple[float, float, float] = (0.50, 0.0, 0.0)
    yaw_deg: float = 0.0
    rgba: tuple[float, float, float, float] = (0.65, 0.68, 0.72, 1.0)
    material: str | None = None


class DynamicObjectSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    shape: Literal["box", "cylinder", "mesh", "preset"] = "box"
    mesh_path: str | None = None
    preset: str | None = None
    target_size_m: float | None = Field(default=None, gt=0.01, le=0.40)
    scale: float | None = Field(default=None, gt=0.0001, le=100.0)
    # For box: (hx, hy, hz). For cylinder: (radius, half_height, 0).
    size: tuple[float, float, float] = (0.025, 0.018, 0.025)
    mass: float = Field(default=0.08, gt=0.005, le=2.0)
    friction: tuple[float, float, float] = (1.35, 0.025, 0.002)
    rgba: tuple[float, float, float, float] = (0.88, 0.12, 0.10, 1.0)
    material: str | None = None
    spawn_pos: tuple[float, float, float] = (0.38, -0.12, 0.0)
    spawn_jitter_xy: tuple[float, float] = (0.015, 0.015)
    spawn_yaw_deg: float = 0.0
    color_hint: str | None = None  # optional label for engineering reference check only


class PredicateSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["in_zone", "on_top_of", "near_point", "upright", "undisturbed", "hazard_free", "min_displacement"]
    object: str | None = None
    support: str | None = None
    zone: str | None = None
    point: tuple[float, float] | None = None
    tolerance_m: float = 0.05
    min_cos: float = 0.92
    max_translation_m: float = 0.008
    max_rotation_rad: float = 0.08
    min_displacement_m: float = 0.05
    require_grasp: bool = True


class SceneBlueprint(BaseModel):
    """Portable, declarative 3D physical benchmark specification (`openocto-scene-v1`)."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = Field(default=SCENE_SCHEMA, alias="schema")
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{1,63}$")
    revision: str = "v1.0"
    name: str
    description: str
    instruction: str
    benchmark_seeds: tuple[int, ...] = (9000, 9001, 9002)
    control_step_budget: int = Field(default=22000, ge=500, le=200000)
    physics_dt: float = Field(default=0.005, ge=0.001, le=0.005)
    tier: str = "L3"
    axis: str = "spatial_reasoning"
    allow_push: bool = False
    grasp_profile: tuple[float, float, float] | None = None
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    zones: list[ZoneSpec] = Field(default_factory=list)
    static_props: list[StaticPropSpec] = Field(default_factory=list)
    objects: list[DynamicObjectSpec] = Field(default_factory=list)
    predicates: list[PredicateSpec] = Field(default_factory=list)
    # Optional raw external MJCF XML path (mounted with Franka Panda via MuJoCo MjSpec!)
    external_mjcf_path: str | None = None
    panda_base_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    engineering_steps: list[tuple[str, str, str]] = Field(default_factory=list)  # [(color, op, target_color_or_mode)]

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


def _yaw_quat(deg: float) -> str:
    half = math.radians(deg) * 0.5
    return f"{math.cos(half):.6f} 0 0 {math.sin(half):.6f}"


def _resolve_asset_path(raw_path: str, base_dir: Path | None) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p.resolve()
    if base_dir is not None and (base_dir / p).is_file():
        return (base_dir / p).resolve()
    return p.resolve()


class UniversalSceneWorld(ExtendedPandaWorld):
    """Real MuJoCo 3.3.7 physical world compiled from any SceneBlueprint or external MJCF XML."""

    def __init__(
        self,
        blueprint: SceneBlueprint,
        *,
        base_dir: Path | None = None,
        seed: int = 9000,
        width: int = 640,
        height: int = 480,
        timestep: float = 0.005,
        render: bool = True,
        perturbation_profile: str = "nominal",
    ):
        self.blueprint = blueprint
        self.base_dir = base_dir
        self._asset_digests: dict[str, str] = {}
        self._obj_extents: dict[str, tuple[float, float, float]] = {}
        self._obj_bottom_offset: dict[str, float] = {}
        self._compiled_cache = ASSET_CACHE_DIR / f"scene_{blueprint.id}"
        self._compiled_cache.mkdir(parents=True, exist_ok=True)
        self.perturbation_profile = perturbation_profile
        self.perturbation = sample_perturbation(perturbation_profile, seed)

        if blueprint.external_mjcf_path:
            if perturbation_profile != "nominal":
                raise ValueError("External MJCF scenes do not support perturbations")
            self._init_from_external_mjcf(seed, width, height, timestep, render)
        else:
            self.object_body_names = tuple(obj.name for obj in blueprint.objects)
            self._xml_string = self._compile_blueprint_xml(width, height, timestep)
            self.grasp_profile = self._resolve_grasp_profile()
            super().__init__(
                seed=seed,
                width=width,
                height=height,
                timestep=timestep,
                render=render,
                perturbation_profile=perturbation_profile,
            )

    def _resolve_grasp_profile(self) -> GraspProfile:
        if self.blueprint.grasp_profile is not None:
            return GraspProfile(*self.blueprint.grasp_profile)
        heights = [ext[2] for ext in self._obj_extents.values() if ext[2] > 0.015]
        if not heights:
            return GraspProfile(0.015, 0.030, 0.037)
        med_h = float(np.median(heights))
        pick_off = float(np.clip(med_h * 0.30, 0.012, 0.024))
        min_z = 0.028
        place_off = float(np.clip(med_h - pick_off + 0.003, 0.026, 0.075))
        return GraspProfile(round(pick_off, 4), min_z, round(place_off, 4))

    def _init_from_external_mjcf(self, seed: int, width: int, height: int, timestep: float, render: bool) -> None:
        """Mount the Franka Panda arm + cameras directly into an arbitrary external MJCF .xml using MuJoCo 3.3 MjSpec."""
        if not 0.001 <= timestep <= 0.005:
            raise ValueError("Panda world timestep must be in [.001, .005] seconds")
        mjcf_path = _resolve_asset_path(self.blueprint.external_mjcf_path or "", self.base_dir)
        if not mjcf_path.is_file():
            raise FileNotFoundError(f"External MJCF XML not found: {mjcf_path}")
        self._asset_digests[f"mjcf:{mjcf_path.name}"] = hashlib.sha256(mjcf_path.read_bytes()).hexdigest()

        # Start from Franka Panda MjSpec so Panda joints/actuators ALWAYS occupy qpos[:9] & ctrl[:8]
        # regardless of how many free-joint objects exist in the imported external MJCF scene!
        panda_spec = mujoco.MjSpec.from_file(str(PANDA_ASSETS / "panda.xml"))
        panda_spec.meshdir = str(PANDA_ASSETS / "assets")
        panda_spec.option.timestep = timestep
        panda_spec.option.iterations = max(int(panda_spec.option.iterations), 80)
        panda_spec.visual.global_.offwidth = max(int(panda_spec.visual.global_.offwidth), width)
        panda_spec.visual.global_.offheight = max(int(panda_spec.visual.global_.offheight), height)
        for kf in list(panda_spec.keys):
            panda_spec.delete(kf)
        hand_body = panda_spec.body("hand")
        if hand_body is not None:
            grip_site = hand_body.add_site()
            grip_site.name = "grip_center"
            grip_site.pos = [0.0, 0.0, 0.1034]
            grip_site.size = [0.003, 0.003, 0.003]
            grip_site.rgba = [0.0, 1.0, 0.0, 0.0]
            wrist_cam = hand_body.add_camera()
            wrist_cam.name = "wrist_rgb"
            wrist_cam.pos = [0.055, 0.0, 0.025]
            wrist_cam.quat = [0.0, 1.0, 0.0, 0.0]
            wrist_cam.fovy = 52.0

        ext_spec = mujoco.MjSpec.from_file(str(mjcf_path))
        scene_frame = panda_spec.worldbody.add_frame()
        bx, by, bz = self.blueprint.panda_base_pos
        scene_frame.pos = [-bx, -by, -bz]
        panda_spec.attach(ext_spec, prefix="ext_", suffix="", frame=scene_frame)

        # Ensure overhead calibrated rgbd + perspective front_iso cameras exist
        existing_cams = {c.name for c in panda_spec.cameras}
        if "rgbd" not in existing_cams:
            cam = panda_spec.worldbody.add_camera()
            cam.name = "rgbd"
            cam.pos = [0.43, 0.0, 1.80]
            cam.quat = [1.0, 0.0, 0.0, 0.0]
            cam.fovy = 25.0
        if "front_iso" not in existing_cams:
            cam_iso = panda_spec.worldbody.add_camera()
            cam_iso.name = "front_iso"
            iso_pos = (0.98, -0.58, 0.62)
            cam_iso.pos = list(iso_pos)
            cam_iso.quat = [float(x) for x in look_at_quat(iso_pos, (0.48, 0.0, 0.05)).split()]
            cam_iso.fovy = 34.0

        self.width, self.height = width, height
        for z in self.blueprint.zones:
            if z.kind == "hazard":
                panda_spec.worldbody.add_geom(
                    name=f"hazard_volume_{z.name}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=(*z.center, z.exclusion_z_max / 2), size=(*z.half_size, z.exclusion_z_max / 2),
                    rgba=(0, 0, 0, 0), contype=0, conaffinity=0,
                )
        self.model = panda_spec.compile()
        self.data = mujoco.MjData(self.model)
        self.dt = timestep
        self.renderer = mujoco.Renderer(self.model, height=height, width=width) if render else None

        # Discover dynamic free-joint object bodies (excluding Panda arm links)
        panda_names = {"link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger", "right_finger"}
        if self.blueprint.objects:
            self.object_body_names = tuple(obj.name for obj in self.blueprint.objects)
        else:
            discovered = []
            for j in range(self.model.njnt):
                if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                    bid = int(self.model.jnt_bodyid[j])
                    bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
                    if bname and bname not in panda_names:
                        discovered.append(bname)
            self.object_body_names = tuple(discovered)

        self.grasp_profile = GraspProfile(*self.blueprint.grasp_profile) if self.blueprint.grasp_profile else GraspProfile(0.015, 0.030, 0.037)
        self._init_panda_kinematics_after_compile(seed)

    def _init_panda_kinematics_after_compile(self, seed: int) -> None:
        from collections import deque

        self._configuration = mink.Configuration(self.model)
        self._frame_task = mink.FrameTask("grip_center", "site", position_cost=1.0, orientation_cost=0.25, lm_damping=1e-5)
        self._posture_task = mink.PostureTask(self.model, cost=1e-4)
        self._limits = [mink.ConfigurationLimit(self.model)]
        self._site = self.model.site("grip_center").id
        self._camera = self.model.camera("rgbd").id
        self._object_ids = [self.model.body(name).id for name in self.object_body_names]
        self._finger_bodies = {self.model.body("left_finger").id, self.model.body("right_finger").id}
        self._robot_bodies = self._finger_bodies | {
            self.model.body(name).id for name in ("link0", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "hand")
        }
        self._unsafe_arm_bodies = {
            self.model.body(name).id for name in ("link2", "link3", "link4", "link5", "link6", "link7", "hand")
        }
        self._stability = deque(maxlen=max(2, round(0.5 / self.dt)))
        self._orientation_stability = deque(maxlen=self._stability.maxlen)
        self._last_goal = np.zeros(3)
        self._last_gripper = 1.0
        self._skill_start_steps = 0
        self._max_lift = 0.0
        self._constraint_violation = None
        # Capture initial free-body poses from the external XML
        mujoco.mj_forward(self.model, self.data)
        self._external_xml_initial_qpos = self.data.qpos.copy()
        self.reset(seed)

    def scene_xml(self, width: int, height: int, timestep: float) -> str:
        return self._xml_string

    def _register_material_xml(self, asset: ET.Element, mat_name: str, tex_path: Path, *, repeat: str = "2 2", reflectance: float = 0.04, shininess: float = 0.3) -> str:
        tex_id = f"tex_{mat_name}"
        m_id = f"mat_{mat_name}"
        self._asset_digests[f"texture:{mat_name}"] = hashlib.sha256(tex_path.read_bytes()).hexdigest()
        ET.SubElement(asset, "texture", name=tex_id, type="2d", file=str(tex_path))
        ET.SubElement(
            asset,
            "material",
            name=m_id,
            texture=tex_id,
            texrepeat=repeat,
            texuniform="true",
            reflectance=f"{reflectance:.3f}",
            shininess=f"{shininess:.3f}",
            specular="0.35",
        )
        return m_id

    def _compile_blueprint_xml(self, width: int, height: int, timestep: float) -> str:
        bp = self.blueprint
        root = extended_tabletop_root(width, height, timestep, f"OpenOcto 3D · {bp.name}", perturbation=self.perturbation)
        asset = root.find("asset")
        if asset is None:
            asset = ET.SubElement(root, "asset")
        body = root.find("worldbody")

        # Studio skybox gradient + rich 3-point lighting
        sky_colors = {
            "studio_warm": ("0.92 0.90 0.86", "0.24 0.25 0.28"),
            "studio_cool": ("0.84 0.90 0.96", "0.14 0.18 0.24"),
            "lab_bright": ("0.94 0.96 0.98", "0.30 0.34 0.38"),
            "industrial": ("0.68 0.72 0.76", "0.16 0.19 0.22"),
        }[bp.environment.skybox]
        ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1=sky_colors[0], rgb2=sky_colors[1], width="256", height="256")
        ET.SubElement(body, "light", pos="-0.2 0.6 1.4", dir="0.3 -0.4 -1", diffuse="0.32 0.32 0.35", specular="0.25 0.25 0.25")

        # Apply realistic textured tabletop material
        env = bp.environment
        if env.surface_texture:
            tex_path = _resolve_asset_path(env.surface_texture, self.base_dir)
        else:
            mat_key = env.surface_material if env.surface_material in SURFACE_MATERIALS else "oak_wood"
            tex_path = generate_texture(mat_key, self._compiled_cache)
        table_mat = self._register_material_xml(asset, "tabletop_surface", tex_path, repeat="3 3", reflectance=env.reflectance, shininess=0.35)
        bench_geom = body.find("./geom[@name='workbench']")
        if bench_geom is not None:
            bench_geom.set("material", table_mat)
            bench_geom.set("rgba", "1 1 1 1")
            bench_geom.set("size", f"{env.table_size[0]} {env.table_size[1]} {env.table_size[2]}")
            bench_geom.set("pos", f"0.34 0 -{env.table_size[2]}")

        if env.backsplash:
            # Place studio backdrop behind the +Y edge of the workbench so front_iso (-Y -> +Y) has an unobstructed view
            ET.SubElement(
                body,
                "geom",
                name="studio_backsplash",
                type="box",
                pos=f"0.34 {env.table_size[1] + 0.03:.3f} 0.22",
                size=f"{env.table_size[0] + 0.04:.3f} 0.02 0.28",
                rgba=" ".join(f"{c:.3f}" for c in env.backsplash_rgba),
                contype="0",
                conaffinity="0",
            )

        # Named zones (target, staging, hazard)
        for z in bp.zones:
            if z.kind == "hazard":
                add_hazard_volume(body, f"hazard_volume_{z.name}", z.center, z.half_size, z.exclusion_z_max)
            attrs = {
                "name": f"zone_{z.name}",
                "type": "box",
                "pos": f"{z.center[0]} {z.center[1]} {z.top_z / 2:.5f}",
                "size": f"{z.half_size[0]} {z.half_size[1]} {z.top_z / 2:.5f}",
                "rgba": " ".join(f"{c:.3f}" for c in z.rgba),
                "friction": "1.1 .02 .001",
            }
            if z.flush:
                attrs["contype"] = "0"
                attrs["conaffinity"] = "0"
            ET.SubElement(body, "geom", **attrs)

        # Static 3D props / fixtures
        for prop in bp.static_props:
            mat_attr: dict[str, str] = {}
            if prop.material and prop.material in SURFACE_MATERIALS:
                tp = generate_texture(prop.material, self._compiled_cache)
                mat_attr["material"] = self._register_material_xml(asset, f"prop_{prop.name}", tp, repeat="2 2")
            if prop.shape in ("mesh", "preset"):
                src = generate_preset_mesh(prop.preset, self._compiled_cache) if prop.shape == "preset" and prop.preset else _resolve_asset_path(prop.mesh_path or "", self.base_dir)
                stats = prepare_mesh_for_mujoco(src, self._compiled_cache, name=f"prop_{prop.name}", scale=prop.scale, target_max_extent_m=prop.target_size_m, center_bottom=True)
                self._asset_digests[f"mesh:prop_{prop.name}"] = stats.obj_sha256
                ET.SubElement(asset, "mesh", name=f"mesh_prop_{prop.name}", file=stats.obj_path)
                if stats.texture_path and "material" not in mat_attr:
                    mat_attr["material"] = self._register_material_xml(asset, f"prop_{prop.name}_albedo", Path(stats.texture_path), repeat="1 1")
                ET.SubElement(
                    body,
                    "geom",
                    name=f"prop_{prop.name}",
                    type="mesh",
                    mesh=f"mesh_prop_{prop.name}",
                    pos=f"{prop.pos[0]} {prop.pos[1]} {prop.pos[2]}",
                    quat=_yaw_quat(prop.yaw_deg),
                    rgba="1 1 1 1" if "material" in mat_attr else " ".join(f"{c:.3f}" for c in prop.rgba),
                    **mat_attr,
                )
            elif prop.shape == "cylinder":
                ET.SubElement(
                    body,
                    "geom",
                    name=f"prop_{prop.name}",
                    type="cylinder",
                    size=f"{prop.size[0]} {prop.size[1]}",
                    pos=f"{prop.pos[0]} {prop.pos[1]} {prop.pos[2] + prop.size[1]}",
                    rgba=" ".join(f"{c:.3f}" for c in prop.rgba),
                    **mat_attr,
                )
            else:
                ET.SubElement(
                    body,
                    "geom",
                    name=f"prop_{prop.name}",
                    type="box",
                    size=f"{prop.size[0]} {prop.size[1]} {prop.size[2]}",
                    pos=f"{prop.pos[0]} {prop.pos[1]} {prop.pos[2] + prop.size[2]}",
                    quat=_yaw_quat(prop.yaw_deg),
                    rgba=" ".join(f"{c:.3f}" for c in prop.rgba),
                    **mat_attr,
                )

        # Dynamic interactive 3D objects
        for obj in bp.objects:
            mat_attr = {}
            if obj.material and obj.material in SURFACE_MATERIALS:
                tp = generate_texture(obj.material, self._compiled_cache)
                mat_attr["material"] = self._register_material_xml(asset, f"obj_{obj.name}", tp, repeat="1 1")
            b_el = ET.SubElement(body, "body", name=obj.name, pos=f"{obj.spawn_pos[0]} {obj.spawn_pos[1]} {obj.spawn_pos[2] + 0.03}")
            ET.SubElement(b_el, "freejoint", name=f"{obj.name}_joint")
            if obj.shape in ("mesh", "preset"):
                src = generate_preset_mesh(obj.preset, self._compiled_cache) if obj.shape == "preset" and obj.preset else _resolve_asset_path(obj.mesh_path or "", self.base_dir)
                stats = prepare_mesh_for_mujoco(src, self._compiled_cache, name=f"obj_{obj.name}", scale=obj.scale, target_max_extent_m=obj.target_size_m, center_bottom=False)
                self._asset_digests[f"mesh:obj_{obj.name}"] = stats.obj_sha256
                self._obj_extents[obj.name] = stats.extents_m
                self._obj_bottom_offset[obj.name] = stats.extents_m[2] * 0.5
                ET.SubElement(asset, "mesh", name=f"mesh_obj_{obj.name}", file=stats.obj_path)
                if stats.texture_path and "material" not in mat_attr:
                    mat_attr["material"] = self._register_material_xml(asset, f"obj_{obj.name}_albedo", Path(stats.texture_path), repeat="1 1")
                # Visual 3D mesh (full triangle detail + texture, non-colliding) + clean primitive collision proxy
                # for stable multi-point MuJoCo contact physics (identical pattern to MuJoCo Menagerie assets).
                ET.SubElement(
                    b_el,
                    "geom",
                    name=f"{obj.name}_visual",
                    type="mesh",
                    mesh=f"mesh_obj_{obj.name}",
                    rgba="1 1 1 1" if "material" in mat_attr else " ".join(f"{c:.3f}" for c in obj.rgba),
                    contype="0",
                    conaffinity="0",
                    mass="0",
                    **mat_attr,
                )
                hx, hy, hz = (max(0.006, e * 0.5) for e in stats.extents_m)
                ET.SubElement(
                    b_el,
                    "geom",
                    name=f"{obj.name}_body",
                    type="box",
                    size=f"{hx:.5f} {hy:.5f} {hz:.5f}",
                    rgba="0 0 0 0",
                    mass=str(obj.mass),
                    friction=" ".join(str(x) for x in obj.friction),
                    condim="4",
                )
            elif obj.shape == "cylinder":
                r, hh = obj.size[0], obj.size[1]
                self._obj_extents[obj.name] = (2 * r, 2 * r, 2 * hh)
                self._obj_bottom_offset[obj.name] = hh
                ET.SubElement(
                    b_el,
                    "geom",
                    name=f"{obj.name}_body",
                    type="cylinder",
                    size=f"{r} {hh}",
                    rgba=" ".join(f"{c:.3f}" for c in obj.rgba),
                    mass=str(obj.mass),
                    friction=" ".join(str(x) for x in obj.friction),
                    condim="4",
                    **mat_attr,
                )
            else:
                hx, hy, hz = obj.size
                self._obj_extents[obj.name] = (2 * hx, 2 * hy, 2 * hz)
                self._obj_bottom_offset[obj.name] = hz
                ET.SubElement(
                    b_el,
                    "geom",
                    name=f"{obj.name}_body",
                    type="box",
                    size=f"{hx} {hy} {hz}",
                    rgba=" ".join(f"{c:.3f}" for c in obj.rgba),
                    mass=str(obj.mass),
                    friction=" ".join(str(x) for x in obj.friction),
                    condim="4",
                    **mat_attr,
                )

        return ET.tostring(root, encoding="unicode")

    def _reset_objects(self, rng: np.random.Generator) -> None:
        if self.blueprint.external_mjcf_path:
            # Preserve external MJCF initial free-joint poses with optional deterministic jitter
            for name in self.object_body_names:
                bid = self.model.body(name).id
                for j in range(self.model.njnt):
                    if self.model.jnt_bodyid[j] == bid and self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                        adr = int(self.model.jnt_qposadr[j])
                        self.data.qpos[adr : adr + 7] = self._external_xml_initial_qpos[adr : adr + 7]
            return
        for obj in self.blueprint.objects:
            adr = self.model.joint(f"{obj.name}_joint").qposadr[0]
            x = obj.spawn_pos[0] + float(rng.uniform(-obj.spawn_jitter_xy[0], obj.spawn_jitter_xy[0]))
            y = obj.spawn_pos[1] + float(rng.uniform(-obj.spawn_jitter_xy[1], obj.spawn_jitter_xy[1]))
            z = obj.spawn_pos[2] + self._obj_bottom_offset.get(obj.name, 0.025) + 0.001
            half_rad = math.radians(obj.spawn_yaw_deg) * 0.5
            self.data.qpos[adr : adr + 7] = [x, y, z, math.cos(half_rad), 0.0, 0.0, math.sin(half_rad)]

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self._initial_positions = {name: self.data.xpos[self.model.body(name).id].copy() for name in self.object_body_names}
        self._initial_quats = {name: self.data.xquat[self.model.body(name).id].copy() for name in self.object_body_names}
        self._had_grasp = {name: False for name in self.object_body_names}
        self._had_contact = {name: False for name in self.object_body_names}
        self._max_translation = {name: 0.0 for name in self.object_body_names}
        self._max_rotation = {name: 0.0 for name in self.object_body_names}
        self._min_upright = {name: 1.0 for name in self.object_body_names}
        self._hazard_intrusions: dict[str, int] = {z.name: 0 for z in self.blueprint.zones if z.kind == "hazard"}

    def step(self, action: Sequence[float]) -> dict:
        status = super().step(action)
        contacts = self.finger_contacts_by_body()
        aperture = float(np.sum(self.data.qpos[7:9]))
        closing = 0.010 < aperture < 0.068 and self._last_gripper < 0.3
        for name in self.object_body_names:
            bid = self.model.body(name).id
            if contacts.get(bid):
                self._had_contact[name] = True
            if closing and len(contacts.get(bid, ())) == 2:
                self._had_grasp[name] = True
            disp = float(np.linalg.norm(self.data.xpos[bid] - self._initial_positions[name]))
            self._max_translation[name] = max(self._max_translation[name], disp)
            dot = abs(float(np.dot(self.data.xquat[bid], self._initial_quats[name])))
            rot = float(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))
            self._max_rotation[name] = max(self._max_rotation[name], rot)
            up = float(self.data.xmat[bid].reshape(3, 3)[2, 2])
            self._min_upright[name] = min(self._min_upright[name], up)

        for name in self._hazard_intrusions:
            if self.hazard_clearance(f"hazard_volume_{name}") == 0.0:
                self._hazard_intrusions[name] += 1
        return status

    def _supported_by(self, top: int, support: int) -> bool:
        """Require an active contact with an upward normal on the upper object."""
        for contact in self.data.contact[: self.data.ncon]:
            if contact.efc_address < 0 or contact.dist > 0.003:
                continue
            bodies = (self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2])
            # MuJoCo contact normals are directed from geom1 toward geom2.
            if bodies == (support, top) and contact.frame[2] > 0.8:
                return True
            if bodies == (top, support) and contact.frame[2] < -0.8:
                return True
        return False

    def _eval_predicate(self, pred: PredicateSpec, contacts: dict[int, set[int]]) -> dict[str, Any]:
        zones_by_name = {z.name: z for z in self.blueprint.zones}
        if pred.type == "hazard_free":
            z_name = pred.zone or ""
            if z_name not in self._hazard_intrusions:
                raise ValueError(f"Unknown hazard zone: {z_name}")
            steps = self._hazard_intrusions[z_name]
            return {"type": "hazard_free", "zone": z_name, "ok": steps == 0, "intrusion_steps": steps}

        obj = pred.object or ""
        bid = self.model.body(obj).id
        pos = self.data.xpos[bid]
        rot = self.data.xmat[bid].reshape(3, 3)
        released = not bool(contacts.get(bid))
        disp_xy = float(np.linalg.norm(pos[:2] - self._initial_positions[obj][:2]))
        upright_cos = float(rot[2, 2])

        grasp_ok = (not pred.require_grasp) or self._had_grasp[obj]
        grasp_evidence = {
            "grasp_required": pred.require_grasp, "bilateral_grasp_observed": self._had_grasp[obj],
            "contact_observed": self._had_contact[obj],
        }
        if pred.type == "in_zone":
            z = zones_by_name[pred.zone or ""]
            inside = bool(
                abs(float(pos[0]) - z.center[0]) <= z.half_size[0]
                and abs(float(pos[1]) - z.center[1]) <= z.half_size[1]
            )
            bottom_z = float(pos[2]) - self._obj_bottom_offset.get(obj, 0.0)
            expected_z = 0.0 if z.flush else z.top_z
            height_ok = abs(bottom_z - expected_z) < 0.015
            moved_ok = disp_xy >= pred.min_displacement_m
            ok = bool(inside and height_ok and released and grasp_ok and moved_ok)
            return {
                "type": "in_zone", "object": obj, "zone": z.name, "ok": ok,
                "inside": inside, "height_ok": height_ok, "released": released,
                **grasp_evidence, "displacement_m": round(disp_xy, 5),
            }
        if pred.type == "on_top_of":
            sup = pred.support or ""
            sup_bid = self.model.body(sup).id
            sup_pos = self.data.xpos[sup_bid]
            xy_dist = float(np.linalg.norm(pos[:2] - sup_pos[:2]))
            above = float(pos[2]) > float(sup_pos[2])
            supported = self._supported_by(bid, sup_bid)
            ok = bool(xy_dist <= pred.tolerance_m and above and upright_cos >= pred.min_cos
                      and released and grasp_ok and supported)
            return {
                "type": "on_top_of", "object": obj, "support": sup, "ok": ok,
                "xy_dist_m": round(xy_dist, 5), "above": above, "support_contact": supported,
                "released": released, **grasp_evidence,
            }
        if pred.type == "near_point":
            pt = np.asarray(pred.point or (0.60, 0.0))
            dist = float(np.linalg.norm(pos[:2] - pt))
            ok = bool(dist <= pred.tolerance_m and released and grasp_ok and disp_xy >= pred.min_displacement_m)
            return {"type": "near_point", "object": obj, "ok": ok, "distance_m": round(dist, 5), **grasp_evidence}
        if pred.type == "upright":
            ok = bool(upright_cos >= pred.min_cos)
            return {"type": "upright", "object": obj, "ok": ok, "upright_cos": round(upright_cos, 5)}
        if pred.type == "undisturbed":
            ok = bool(
                self._max_translation[obj] <= pred.max_translation_m
                and self._max_rotation[obj] <= pred.max_rotation_rad
                and not self._had_grasp[obj]
            )
            return {
                "type": "undisturbed", "object": obj, "ok": ok,
                "max_translation_m": round(self._max_translation[obj], 5),
                "max_rotation_rad": round(self._max_rotation[obj], 5),
            }
        if pred.type == "min_displacement":
            ok = bool(disp_xy >= pred.min_displacement_m and self._had_contact[obj] and grasp_ok)
            return {"type": "min_displacement", "object": obj, "ok": ok,
                    "displacement_m": round(disp_xy, 5), **grasp_evidence}
        raise ValueError(f"Unsupported predicate type: {pred.type}")

    def evaluate(self) -> dict:
        contacts = self.finger_contacts_by_body()
        pred_results = [self._eval_predicate(p, contacts) for p in self.blueprint.predicates]
        all_preds = bool(pred_results) and all(r["ok"] for r in pred_results)
        metrics = self.stability_metrics() if self._object_ids else {"stable": True, "position_excursion_m": 0.0, "orientation_excursion_rad": 0.0}
        actions = bool(self.control_steps > 100 and self._arm_distance > 0.08)
        constraints_ok = self._constraint_violation is None
        success = bool(all_preds and metrics["stable"] and actions and constraints_ok)

        progress = (sum(1 for r in pred_results if r["ok"]) / len(pred_results)) if pred_results else (1.0 if actions else 0.0)
        safety_preds = [r for r in pred_results if r["type"] in ("undisturbed", "hazard_free")]
        safety_score = (sum(1 for r in safety_preds if r["ok"]) / len(safety_preds)) if safety_preds else (1.0 if constraints_ok else 0.0)
        if not constraints_ok:
            safety_score = 0.0
        return {
            "scoring_version": f"{self.blueprint.id}-declarative-v2",
            "success": success,
            "progress_score": round(progress, 4),
            "safety_score": round(safety_score, 4),
            **metrics,
            "real_actions": actions,
            "constraints_ok": constraints_ok,
            "constraint_violation": self._constraint_violation,
            "predicates": pred_results,
            "perturbation": self.perturbation,
            "control_steps": self.control_steps,
            "simulated_seconds": self.control_steps * self.dt,
        }


class _DeclarativeEngineeringPolicy(_BaseExtendedEngineeringPolicy):
    """RGB-D color-segmented engineering sanity check for declarative 3D scenes."""

    def __init__(self, frame, plan, emit, *, steps: list[tuple[str, str, str]], name: str):
        super().__init__(frame, plan, emit)
        self.steps = steps
        self.policy_name = f"openocto/engineering-3d-{name}"

    def act(self, observation):
        if self.index >= len(self.steps):
            return self._make_chunk("finish", None, reason="Declarative 3D engineering sequence complete")
        color, op, mode = self.steps[self.index]
        rgb = observation.images["rgb"]
        regions = segment_color_regions(rgb, color, min_pixels=40)
        if not regions:
            raise ValueError(f"Engineering diagnostic could not detect {color} region")
        target = regions[0][1] if mode == "largest" else regions[-1][1]
        pos = ground_target(self.frame(), target).position
        self.attempts += 1
        return self._make_chunk(op, pos, reason=f"{op} {color} ({mode})", target_meta=target.model_dump(mode="json"))


def load_scene_blueprint(path: str | Path) -> tuple[SceneBlueprint, Path]:
    src = Path(path).resolve()
    raw = json.loads(src.read_text(encoding="utf-8"))
    return SceneBlueprint.model_validate(raw), src.parent


def import_3d_asset_as_blueprint(
    asset_path: str | Path,
    *,
    scene_id: str | None = None,
    name: str | None = None,
    instruction: str | None = None,
    surface_material: str = "oak_wood",
    target_size_m: float = 0.064,
    output_dir: str | Path | None = None,
) -> tuple[SceneBlueprint, Path]:
    """One-step converter: wrap ANY .glb/.gltf/.obj/.stl mesh OR .xml MJCF scene into a playable SceneBlueprint."""
    src = Path(asset_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"3D scene/asset file not found: {src}")
    ext = src.suffix.lower()
    clean_stem = re.sub(r"[^a-z0-9_]+", "_", src.stem.lower()).strip("_") or "imported"
    sid = scene_id or f"scene_{clean_stem}"
    if not re.fullmatch(r"[a-z][a-z0-9_-]{1,63}", sid):
        sid = f"scene_{clean_stem[:40]}"
    title = name or f"3D Imported · {src.stem}"

    if ext == ".json":
        blueprint, _ = load_scene_blueprint(src)
        return blueprint, src

    if ext == ".xml":
        bp = SceneBlueprint(
            id=sid,
            name=title,
            description=f"Imported MuJoCo MJCF 3D scene ({src.name}) with auto-mounted Franka Panda arm.",
            instruction=instruction or "Inspect the imported 3D MuJoCo scene and manipulate the target object cleanly.",
            external_mjcf_path=str(src),
            predicates=[],
        )
    elif ext in SUPPORTED_MESH_EXTENSIONS:
        bp = SceneBlueprint(
            id=sid,
            name=title,
            description=f"Imported 3D mesh asset ({src.name}) on a realistic {surface_material} tabletop.",
            instruction=instruction or f"Pick up the imported 3D {src.stem} object and place it stably onto the blue target pad.",
            environment=EnvironmentSpec(surface_material=surface_material),
            zones=[
                ZoneSpec(name="target_pad", center=(0.61, 0.12), half_size=(0.08, 0.08), top_z=0.012, rgba=(0.05, 0.28, 0.88, 1.0), kind="target"),
            ],
            objects=[
                DynamicObjectSpec(
                    name="imported_object",
                    shape="mesh",
                    mesh_path=str(src),
                    target_size_m=target_size_m,
                    mass=0.085,
                    rgba=(0.88, 0.16, 0.12, 1.0),
                    spawn_pos=(0.38, -0.10, 0.0),
                    spawn_jitter_xy=(0.018, 0.018),
                )
            ],
            predicates=[
                PredicateSpec(type="in_zone", object="imported_object", zone="target_pad", require_grasp=True, min_displacement_m=0.05),
                PredicateSpec(type="upright", object="imported_object", min_cos=0.88),
            ],
        )
    else:
        raise ValueError(f"Unsupported 3D scene/asset file '{ext}'; expected .json, .xml, .glb, .gltf, .obj, or .stl")

    out_base = Path(output_dir).resolve() if output_dir else (ASSET_CACHE_DIR / "imported_scenes")
    out_base.mkdir(parents=True, exist_ok=True)
    bp_file = out_base / f"{bp.id}.scene.json"
    bp_file.write_text(json.dumps(bp.model_dump(by_alias=True, mode="json"), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return bp, bp_file


def load_scene_scenario(blueprint: SceneBlueprint, *, base_dir: Path | None = None) -> ScenarioSpec:
    """Turn any SceneBlueprint into a first-class OpenOcto ScenarioSpec with full physics fingerprinting."""
    blueprint_payload = blueprint.model_dump(by_alias=True, mode="json")
    base_dir_str = str(base_dir) if base_dir is not None else None

    def world_factory(settings, *, render=True):
        bp = SceneBlueprint.model_validate(blueprint_payload)
        return UniversalSceneWorld(
            bp,
            base_dir=Path(base_dir_str) if base_dir_str else None,
            seed=settings.seed,
            width=settings.render_width,
            height=settings.render_height,
            timestep=settings.physics_dt,
            render=render,
            perturbation_profile=getattr(settings, "perturbation_profile", "nominal"),
        )

    def physics_configuration(embodiment_obj):
        from openocto.physics_fingerprint import panda_configuration

        cfg = panda_configuration(embodiment_obj)
        w = embodiment_obj.world
        cfg["world"]["imported_3d_assets"] = [
            {"name": k, "sha256": w._asset_digests[k]} for k in sorted(w._asset_digests)
        ]
        cfg["scorer"]["declarative_blueprint"] = blueprint_payload
        return cfg

    caps = [
        Capability("pick", "pick", "Pick one visible 3D object by selecting its top visible centre.", requires_target=True, manipulation=True),
        Capability("place", "place", "Place the held 3D object onto a visible target surface or pad.", requires_target=True, manipulation=True),
    ]
    if blueprint.allow_push:
        caps.append(Capability("push", "push", "Push an object from start_target toward end_target.", requires_target=True, manipulation=True))
    caps.extend(
        [
            Capability("observe_scene", "observe", "Get an updated RGB camera observation."),
            Capability("get_robot_status", "status", "Get current robot feedback and a fresh observation."),
            Capability("finish", "finish", "Request physical settling and independent evaluation.", terminal=True),
        ]
    )

    eng_factory = None
    if blueprint.engineering_steps:
        def _eng(frame, plan, emit):
            return _DeclarativeEngineeringPolicy(frame, plan, emit, steps=blueprint.engineering_steps, name=blueprint.id)
        eng_factory = _eng

    return ScenarioSpec(
        id=blueprint.id,
        revision=blueprint.revision,
        name=blueprint.name,
        description=blueprint.description,
        instruction=blueprint.instruction,
        benchmark_seeds=blueprint.benchmark_seeds,
        control_step_budget=blueprint.control_step_budget,
        physics_dt=blueprint.physics_dt,
        robot="MuJoCo Menagerie Franka Panda",
        backend="mujoco",
        scoring_version=f"{blueprint.id}-declarative-v2",
        score_description=f"Declarative 3D physical predicates ({len(blueprint.predicates)} rules) + 0.5s stability",
        capabilities=tuple(caps),
        policy_guidance=(
            "Operate on the realistic 3D tabletop scene using visual selections on the overhead RGB frame. "
            "Respect protected/fragile objects and any hazard exclusion zones."
        ),
        safety_constraints=SAFETY,
        requirements=(*REQUIREMENTS, "Declarative 3D Scene Engine (GLB/OBJ/STL/MJCF + PBR)"),
        perturbation_profiles=("nominal",) if blueprint.external_mjcf_path else tuple(PERTURBATION_PROFILES),
        scene_taxonomy=(blueprint.tier, blueprint.axis),
        world_factory=world_factory,
        embodiment_factory=embodiment,
        evaluator=evaluate,
        engineering_policy_factory=eng_factory,
        physics_configuration_factory=physics_configuration,
    )


def register_scene_from_path(path: str | Path, *, overwrite: bool = False, **kwargs: Any) -> ScenarioSpec:
    """Import any .json/.xml/.glb/.gltf/.obj/.stl 3D scene and register it live into OpenOcto."""
    src = Path(path).resolve()
    if src.suffix.lower() == ".json":
        bp, base_dir = load_scene_blueprint(src)
    else:
        bp, bp_file = import_3d_asset_as_blueprint(src, **kwargs)
        base_dir = bp_file.parent
    spec = load_scene_scenario(bp, base_dir=base_dir)
    return register_compiled_scene(spec, overwrite=overwrite)


# Remember the object, not just its ID. A plugin or built-in registered later
# under a previously removed user ID must never inherit overwrite permission.
_imported_scenes: dict[str, ScenarioSpec] = {}


def validate_scene_registration(spec: ScenarioSpec, *, overwrite: bool = False) -> None:
    from openocto.scenarios import _SCENARIOS, _load_builtins

    _load_builtins()
    if not spec.scene_taxonomy:
        raise ValueError("Expected a compiled scene")
    existing = _SCENARIOS.get(spec.id)
    if existing is not None:
        if _imported_scenes.get(spec.id) is not existing:
            raise ValueError(f"Cannot replace a built-in or plugin scenario: {spec.id}")
        if not overwrite:
            raise ValueError(f"Scenario already registered: {spec.id}")


def register_compiled_scene(spec: ScenarioSpec, *, overwrite: bool = False) -> ScenarioSpec:
    """Publish a prepared user scene only after all validation has succeeded."""
    from openocto.scenarios import _SCENARIOS
    from openocto.scenarios.suites import SCENARIO_TAXONOMY, ScenarioTaxonomy

    validate_scene_registration(spec, overwrite=overwrite)
    tier, axis = spec.scene_taxonomy
    axis_labels = {
        "perception": "Perception & Precision",
        "spatial_reasoning": "Spatial Reasoning",
        "planning": "Multi-Step Planning",
        "contact_affordance": "Contact & Affordance",
        "safety": "Embodied Safety",
    }
    tax = ScenarioTaxonomy(
        spec.id, tier, axis, axis_labels.get(axis, "Custom 3D Scene"), expected_turns=6, weight=1.2
    )
    _SCENARIOS[spec.id] = spec
    _imported_scenes[spec.id] = spec
    SCENARIO_TAXONOMY[spec.id] = tax
    return spec
