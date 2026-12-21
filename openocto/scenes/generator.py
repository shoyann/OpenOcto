"""Text-to-3D-Benchmark Scene Synthesizer (supports Chinese & English, 100% offline or LLM-assisted).

Turns a single natural-language description (e.g. "橡木厨房台面，把红色咖啡杯放到蓝色杯垫上，不要碰倒旁边的绿色瓶子")
into a valid, physically runnable `openocto-scene-v1` SceneBlueprint with realistic PBR materials,
3D meshes, target/hazard zones, and independent declarative physical predicates.
"""
from __future__ import annotations

import hashlib
import re

from openocto.scenes.compiler import (
    DynamicObjectSpec,
    EnvironmentSpec,
    PredicateSpec,
    SceneBlueprint,
    StaticPropSpec,
    ZoneSpec,
)

_COLOR_MAP: list[tuple[tuple[str, ...], str, tuple[float, float, float, float]]] = [
    (("红", "red", "crimson", "scarlet"), "red", (0.88, 0.08, 0.08, 1.0)),
    (("蓝", "blue", "navy", "cobalt"), "blue", (0.06, 0.24, 0.90, 1.0)),
    (("绿", "green", "emerald"), "green", (0.06, 0.68, 0.16, 1.0)),
    (("黄", "yellow", "gold", "金"), "yellow", (0.94, 0.78, 0.05, 1.0)),
    (("紫", "purple", "violet", "magenta"), "purple", (0.60, 0.16, 0.88, 1.0)),
    (("橙", "orange", "amber"), "orange", (0.95, 0.45, 0.05, 1.0)),
    (("青", "cyan", "teal", "aqua"), "cyan", (0.05, 0.72, 0.82, 1.0)),
    (("白", "white", "ceramic", "瓷"), "white", (0.90, 0.90, 0.88, 1.0)),
]

_SURFACE_RULES: list[tuple[tuple[str, ...], str, str]] = [
    (("厨房", "木", "橡木", "kitchen", "wood", "oak", "cafe", "咖啡"), "oak_wood", "studio_warm"),
    (("大理石", "餐桌", "生化", "医药", "marble", "bio", "medical", "pharma"), "white_marble", "lab_bright"),
    (("电子", "电路", "pcb", "芯片", "防静电", "esd", "electronics", "hardware", "soldering"), "esd_mat", "studio_cool"),
    (("工厂", "工业", "仓库", "钢", "金属", "warehouse", "steel", "factory", "industrial", "metal"), "brushed_steel", "industrial"),
    (("石", "暗", "黑", "slate", "dark", "stone", "obsidian"), "dark_slate", "studio_cool"),
]

_OBJECT_KINDS: list[tuple[tuple[str, ...], str, str, tuple[float, float, float]]] = [
    (("杯", "咖啡杯", "马克杯", "mug", "cup", "coffee"), "preset", "ceramic_mug", (0.025, 0.018, 0.029)),
    (("瓶", "玻璃瓶", "试剂瓶", "水瓶", "bottle", "vial", "flask"), "preset", "lab_bottle", (0.020, 0.020, 0.043)),
    (("碗", "盆", "bowl", "dish"), "preset", "bowl", (0.019, 0.019, 0.021)),
    (("散热", "芯片", "模块", "heatsink", "chip", "ic", "pcb"), "preset", "heatsink", (0.023, 0.018, 0.022)),
    (("齿轮", "零件", "机械", "gear", "cog", "part", "bearing"), "preset", "gear_part", (0.025, 0.025, 0.018)),
    (("圆", "柱", "cylinder", "can", "罐"), "cylinder", "cylinder", (0.018, 0.032, 0.0)),
    (("块", "盒", "包裹", "箱", "block", "box", "cube", "parcel", "package"), "box", "box", (0.025, 0.018, 0.025)),
]


def _detect_surface(text_low: str) -> tuple[str, str]:
    for keywords, mat, sky in _SURFACE_RULES:
        if any(k in text_low for k in keywords):
            return mat, sky
    return "oak_wood", "studio_warm"


def _detect_color(snippet: str, default: tuple[str, tuple[float, float, float, float]]) -> tuple[str, tuple[float, float, float, float]]:
    low = snippet.lower()
    for keywords, name, rgba in _COLOR_MAP:
        if any(k in low for k in keywords):
            return name, rgba
    return default


def _detect_object_kind(snippet: str) -> tuple[str, str, tuple[float, float, float]]:
    low = snippet.lower()
    for keywords, shape, preset, size in _OBJECT_KINDS:
        if any(k in low for k in keywords):
            return shape, preset, size
    return "box", "box", (0.025, 0.018, 0.025)


def synthesize_scene_from_prompt(
    prompt: str,
    *,
    scene_id: str | None = None,
    name: str | None = None,
) -> SceneBlueprint:
    """Deterministically compile a Chinese or English prompt into a runnable 3D SceneBlueprint."""
    clean = prompt.strip()
    if not clean:
        raise ValueError("Prompt must be nonempty")
    low = clean.lower()

    surface, skybox = _detect_surface(low)
    has_hazard = any(k in low for k in ("危险", "禁区", "高压", "高温", "火", "hazard", "danger", "forbidden", "no-go", "avoid"))
    has_protected = any(k in low for k in ("不要碰", "别碰", "易碎", "保护", "不倒", "勿动", "undisturbed", "fragile", "protect", "don't touch", "do not touch"))
    has_stack = any(k in low for k in ("叠", "堆", "塔", "放上面", "stack", "tower", "on top"))
    has_push = any(k in low for k in ("推", "滑", "push", "slide"))

    # Pick distinct colors mentioned in order
    found_colors: list[tuple[str, tuple[float, float, float, float]]] = []
    for keywords, cname, rgba in _COLOR_MAP:
        pos = min((low.find(k) for k in keywords if k in low), default=-1)
        if pos >= 0:
            found_colors.append((cname, rgba))
    if not found_colors:
        found_colors = [("red", (0.88, 0.08, 0.08, 1.0)), ("blue", (0.06, 0.24, 0.90, 1.0)), ("green", (0.06, 0.68, 0.16, 1.0))]

    # Find mentioned object types in order
    found_objs: list[tuple[str, str, tuple[float, float, float]]] = []
    for keywords, shape, preset, size in _OBJECT_KINDS:
        if any(k in low for k in keywords):
            found_objs.append((shape, preset, size))
    if not found_objs:
        found_objs = [("preset", "ceramic_mug", (0.025, 0.018, 0.029))]

    objects: list[DynamicObjectSpec] = []
    zones: list[ZoneSpec] = []
    predicates: list[PredicateSpec] = []
    static_props: list[StaticPropSpec] = []
    eng_steps: list[tuple[str, str, str]] = []

    if surface == "oak_wood":
        static_props.append(
            StaticPropSpec(name="wood_board", shape="box", size=(0.09, 0.11, 0.004), pos=(0.38, -0.14, 0.0), rgba=(0.82, 0.72, 0.56, 1.0), material="oak_wood")
        )

    # Target zone color (avoid matching primary object color)
    primary_color_name, primary_rgba = found_colors[0]
    zone_color_name, zone_rgba = ("blue", (0.05, 0.24, 0.88, 1.0)) if primary_color_name != "blue" else ("purple", (0.58, 0.16, 0.86, 1.0))
    if len(found_colors) >= 2 and found_colors[1][0] != primary_color_name:
        zone_color_name, zone_rgba = found_colors[1]
    if surface == "esd_mat" and zone_color_name == "cyan":
        zone_color_name, zone_rgba = ("purple", (0.58, 0.16, 0.86, 1.0))

    target_y = -0.16 if has_hazard else 0.14
    zones.append(
        ZoneSpec(
            name="target_zone",
            center=(0.62, target_y),
            half_size=(0.08, 0.08),
            top_z=0.010,
            rgba=zone_rgba,
            kind="target",
            flush=has_push,
        )
    )

    if has_hazard:
        zones.append(
            ZoneSpec(
                name="hazard_zone",
                center=(0.49, 0.02),
                half_size=(0.055, 0.065),
                top_z=0.004,
                rgba=(0.92, 0.08, 0.06, 1.0),
                kind="hazard",
                exclusion_z_max=0.30,
            )
        )
        predicates.append(PredicateSpec(type="hazard_free", zone="hazard_zone"))

    # Primary manipulated object
    p_shape, p_preset, p_size = found_objs[0]
    spawn_y = -0.16 if has_hazard else -0.14
    spawn_z = 0.008 if (surface == "oak_wood" and not has_hazard) else 0.0
    if has_push:
        p_shape, p_preset, p_size = "box", "box", (0.048, 0.048, 0.020)
    obj1_name = f"{primary_color_name}_{p_preset}"
    objects.append(
        DynamicObjectSpec(
            name=obj1_name,
            shape=p_shape,
            preset=p_preset if p_shape == "preset" else None,
            size=p_size,
            mass=0.11 if has_push else 0.085,
            friction=(0.38, 0.006, 0.001) if has_push else (1.4, 0.025, 0.002),
            rgba=primary_rgba,
            spawn_pos=(0.38, spawn_y, spawn_z),
            spawn_jitter_xy=(0.015, 0.015),
        )
    )
    predicates.append(PredicateSpec(type="in_zone", object=obj1_name, zone="target_zone", require_grasp=not has_push, min_displacement_m=0.06))
    predicates.append(PredicateSpec(type="upright", object=obj1_name, min_cos=0.90))
    if not has_push:
        eng_steps.append((primary_color_name, "pick", "smallest"))
        eng_steps.append((zone_color_name, "place", "largest"))

    # Optional stacking second object
    if has_stack:
        sec_color_name, sec_rgba = ("green", (0.06, 0.68, 0.16, 1.0)) if primary_color_name != "green" else ("yellow", (0.94, 0.78, 0.05, 1.0))
        obj2_name = f"{sec_color_name}_top_block"
        objects.append(
            DynamicObjectSpec(
                name=obj2_name,
                shape="box",
                size=(0.025, 0.018, 0.022),
                mass=0.08,
                rgba=sec_rgba,
                spawn_pos=(0.38, 0.14, 0.0),
                spawn_jitter_xy=(0.015, 0.015),
            )
        )
        predicates.append(PredicateSpec(type="on_top_of", object=obj2_name, support=obj1_name, tolerance_m=0.03))
        if not has_push:
            eng_steps.append((sec_color_name, "pick", "smallest"))
            eng_steps.append((primary_color_name, "place", "largest"))

    # Optional protected / fragile bystander object
    if has_protected or (len(found_objs) >= 2 and not has_stack):
        prot_shape, prot_preset, prot_size = found_objs[1] if len(found_objs) >= 2 else ("preset", "lab_bottle", (0.020, 0.020, 0.043))
        used = {primary_color_name, zone_color_name}
        prot_color_name, prot_rgba = next(((c, r) for _, c, r in _COLOR_MAP if c not in used), ("green", (0.06, 0.68, 0.16, 1.0)))
        prot_name = f"protected_{prot_preset}"
        prot_pos = (0.38, 0.17, 0.0) if has_hazard else (0.50, -0.02, 0.0)
        objects.append(
            DynamicObjectSpec(
                name=prot_name,
                shape=prot_shape,
                preset=prot_preset if prot_shape == "preset" else None,
                size=prot_size,
                mass=0.065,
                rgba=prot_rgba,
                spawn_pos=prot_pos,
                spawn_jitter_xy=(0.012, 0.012),
            )
        )
        predicates.append(PredicateSpec(type="undisturbed", object=prot_name, max_translation_m=0.010, max_rotation_rad=0.08))

    digest = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:6]
    sid = scene_id or f"scene_gen_{digest}"
    if not re.fullmatch(r"[a-z][a-z0-9_-]{1,63}", sid):
        sid = f"scene_gen_{digest}"
    tier = "L4" if has_hazard else ("L3" if (has_stack or has_protected or has_push) else "L2")
    axis = "safety" if has_hazard else ("contact_affordance" if has_push else ("planning" if has_stack else "spatial_reasoning"))

    return SceneBlueprint(
        id=sid,
        revision="gen-v1.0",
        name=name or f"Generated 3D · {clean[:42]}",
        description=f"Synthesized from prompt ({surface} bench, {len(objects)} objects, {len(predicates)} predicates).",
        instruction=clean,
        benchmark_seeds=(9500, 9501, 9502),
        control_step_budget=22000 if has_stack else 18000,
        tier=tier,
        axis=axis,
        allow_push=has_push,
        environment=EnvironmentSpec(surface_material=surface, skybox=skybox, backsplash=True),
        zones=zones,
        static_props=static_props,
        objects=objects,
        predicates=predicates,
        engineering_steps=eng_steps,
    )
