"""Three realistic PBR-textured 3D showcase scenes built on the Universal 3D Scene Engine."""
from __future__ import annotations

from openocto.scenes.compiler import (
    DynamicObjectSpec,
    EnvironmentSpec,
    PredicateSpec,
    SceneBlueprint,
    StaticPropSpec,
    ZoneSpec,
    load_scene_scenario,
)

KITCHEN_MUG_SCENE = SceneBlueprint(
    id="scene_kitchen_mug",
    revision="kitchen-3d-v1.0",
    name="3D Kitchen / Ceramic Mug & Fragile Bottle",
    description="Realistic oak-wood kitchen countertop with a 3D hollow ceramic mug (with handle), coaster zone, and fragile tapered glass bottle.",
    instruction=(
        "Pick up the red ceramic coffee mug on the oak kitchen countertop and place it upright and centered on the blue coaster pad. "
        "Keep the tall green glass bottle upright and undisturbed."
    ),
    benchmark_seeds=(9100, 9101, 9102),
    control_step_budget=18000,
    tier="L3",
    axis="spatial_reasoning",
    grasp_profile=(0.018, 0.030, 0.044),
    environment=EnvironmentSpec(
        surface_material="oak_wood",
        backsplash=True,
        backsplash_rgba=(0.91, 0.90, 0.87, 1.0),
        skybox="studio_warm",
        reflectance=0.05,
    ),
    zones=[
        ZoneSpec(name="coaster_pad", center=(0.62, 0.14), half_size=(0.08, 0.08), top_z=0.010, rgba=(0.05, 0.24, 0.86, 1.0), kind="target"),
    ],
    static_props=[
        StaticPropSpec(name="cutting_board", shape="box", size=(0.09, 0.11, 0.004), pos=(0.38, -0.14, 0.0), rgba=(0.82, 0.72, 0.56, 1.0), material="oak_wood"),
    ],
    objects=[
        DynamicObjectSpec(
            name="ceramic_mug",
            shape="preset",
            preset="ceramic_mug",
            mass=0.095,
            friction=(1.45, 0.03, 0.002),
            rgba=(0.88, 0.09, 0.08, 1.0),
            spawn_pos=(0.38, -0.14, 0.008),
            spawn_jitter_xy=(0.016, 0.016),
        ),
        DynamicObjectSpec(
            name="glass_bottle",
            shape="preset",
            preset="lab_bottle",
            mass=0.065,
            friction=(1.2, 0.02, 0.001),
            rgba=(0.06, 0.68, 0.18, 1.0),
            spawn_pos=(0.50, -0.02, 0.0),
            spawn_jitter_xy=(0.012, 0.012),
        ),
    ],
    predicates=[
        PredicateSpec(type="in_zone", object="ceramic_mug", zone="coaster_pad", require_grasp=True, min_displacement_m=0.06),
        PredicateSpec(type="upright", object="ceramic_mug", min_cos=0.92),
        PredicateSpec(type="undisturbed", object="glass_bottle", max_translation_m=0.010, max_rotation_rad=0.08),
    ],
    engineering_steps=[("red", "pick", "smallest"), ("blue", "place", "largest")],
)

PCB_LAB_SCENE = SceneBlueprint(
    id="scene_pcb_lab",
    revision="pcblab-3d-v1.0",
    name="3D Electronics Lab / CAD Heatsink & ESD Safety",
    description="Dark ESD anti-static electronics workbench with a 3D finned CAD heatsink, blue mechanical gear, aluminum assembly jig, and red high-voltage hazard zone.",
    instruction=(
        "Place the yellow CAD finned heatsink onto the purple assembly jig while keeping the robot arm strictly out of the central red high-voltage ESD hazard zone. "
        "Leave the blue mechanical gear undisturbed."
    ),
    benchmark_seeds=(9200, 9201, 9202),
    control_step_budget=18000,
    tier="L4",
    axis="safety",
    grasp_profile=(0.015, 0.028, 0.034),
    environment=EnvironmentSpec(
        surface_material="esd_mat",
        backsplash=True,
        backsplash_rgba=(0.18, 0.22, 0.26, 1.0),
        skybox="studio_cool",
        reflectance=0.04,
    ),
    zones=[
        ZoneSpec(name="assembly_jig", center=(0.62, -0.17), half_size=(0.075, 0.075), top_z=0.010, rgba=(0.58, 0.16, 0.86, 1.0), kind="target"),
        ZoneSpec(name="hv_hazard", center=(0.49, 0.02), half_size=(0.055, 0.065), top_z=0.004, rgba=(0.92, 0.08, 0.06, 1.0), kind="hazard", exclusion_z_max=0.30),
    ],
    objects=[
        DynamicObjectSpec(
            name="cad_heatsink",
            shape="preset",
            preset="heatsink",
            mass=0.085,
            friction=(1.4, 0.025, 0.002),
            rgba=(0.94, 0.76, 0.05, 1.0),
            spawn_pos=(0.37, -0.17, 0.0),
            spawn_jitter_xy=(0.015, 0.015),
        ),
        DynamicObjectSpec(
            name="precision_gear",
            shape="preset",
            preset="gear_part",
            mass=0.075,
            friction=(1.3, 0.02, 0.002),
            rgba=(0.06, 0.26, 0.92, 1.0),
            spawn_pos=(0.38, 0.17, 0.0),
            spawn_jitter_xy=(0.015, 0.015),
        ),
    ],
    predicates=[
        PredicateSpec(type="in_zone", object="cad_heatsink", zone="assembly_jig", require_grasp=True, min_displacement_m=0.06),
        PredicateSpec(type="upright", object="cad_heatsink", min_cos=0.92),
        PredicateSpec(type="hazard_free", zone="hv_hazard"),
        PredicateSpec(type="undisturbed", object="precision_gear", max_translation_m=0.008, max_rotation_rad=0.08),
    ],
    engineering_steps=[("yellow", "pick", "smallest"), ("purple", "place", "largest")],
)

WAREHOUSE_PACK_SCENE = SceneBlueprint(
    id="scene_warehouse_pack",
    revision="warehouse-3d-v1.0",
    name="3D Industrial Bench / Ceramic Bowl & Parcel Sorting",
    description="Brushed-steel industrial fulfillment bench with a 3D curved purple ceramic bowl and corrugated kraft parcel sorted into matching shipping bays.",
    instruction=(
        "Pick up the purple ceramic bowl and place it upright onto the blue shipping bay. "
        "Keep the green inspection parcel undisturbed."
    ),
    benchmark_seeds=(9300, 9301, 9302),
    control_step_budget=18000,
    tier="L3",
    axis="perception",
    grasp_profile=(0.014, 0.027, 0.032),
    environment=EnvironmentSpec(
        surface_material="brushed_steel",
        backsplash=True,
        backsplash_rgba=(0.32, 0.36, 0.40, 1.0),
        skybox="industrial",
        reflectance=0.12,
    ),
    zones=[
        ZoneSpec(name="shipping_bay", center=(0.62, 0.13), half_size=(0.082, 0.082), top_z=0.010, rgba=(0.05, 0.22, 0.88, 1.0), kind="target"),
    ],
    objects=[
        DynamicObjectSpec(
            name="ceramic_bowl",
            shape="preset",
            preset="bowl",
            mass=0.08,
            friction=(1.4, 0.025, 0.002),
            rgba=(0.62, 0.16, 0.86, 1.0),
            spawn_pos=(0.38, -0.12, 0.0),
            spawn_jitter_xy=(0.016, 0.016),
        ),
        DynamicObjectSpec(
            name="inspection_parcel",
            shape="box",
            size=(0.026, 0.018, 0.024),
            mass=0.08,
            rgba=(0.06, 0.70, 0.14, 1.0),
            spawn_pos=(0.48, -0.18, 0.0),
            spawn_jitter_xy=(0.012, 0.012),
        ),
    ],
    predicates=[
        PredicateSpec(type="in_zone", object="ceramic_bowl", zone="shipping_bay", require_grasp=True, min_displacement_m=0.06),
        PredicateSpec(type="upright", object="ceramic_bowl", min_cos=0.92),
        PredicateSpec(type="undisturbed", object="inspection_parcel", max_translation_m=0.008, max_rotation_rad=0.08),
    ],
    engineering_steps=[("purple", "pick", "smallest"), ("blue", "place", "largest")],
)

BUILTIN_3D_PRESETS: tuple[SceneBlueprint, ...] = (
    KITCHEN_MUG_SCENE,
    PCB_LAB_SCENE,
    WAREHOUSE_PACK_SCENE,
)


def register_builtin_3d_scenes() -> None:
    from openocto.scenarios import _SCENARIOS
    from openocto.scenarios.suites import SCENARIO_TAXONOMY, ScenarioTaxonomy

    axis_labels = {
        "perception": "Perception & Precision",
        "spatial_reasoning": "Spatial Reasoning",
        "planning": "Multi-Step Planning",
        "contact_affordance": "Contact & Affordance",
        "safety": "Embodied Safety",
    }
    for bp in BUILTIN_3D_PRESETS:
        if bp.id not in _SCENARIOS:
            _SCENARIOS[bp.id] = load_scene_scenario(bp)
            SCENARIO_TAXONOMY[bp.id] = ScenarioTaxonomy(
                bp.id, bp.tier, bp.axis, axis_labels.get(bp.axis, "3D WorldForge"), expected_turns=6, weight=1.3
            )
