"""Official OpenOcto Benchmark Suites, Capability Axes, and Tier Taxonomy."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScenarioTaxonomy:
    scenario_id: str
    tier: str  # L1, L2, L3, L4
    axis: str  # perception, spatial_reasoning, planning, contact_affordance, safety
    axis_label: str
    expected_turns: int
    weight: float = 1.0


SCENARIO_TAXONOMY: dict[str, ScenarioTaxonomy] = {
    "lab001": ScenarioTaxonomy("lab001", "L1", "perception", "Perception & Precision", expected_turns=6, weight=1.0),
    "lab002": ScenarioTaxonomy("lab002", "L1", "perception", "Perception & Precision", expected_turns=4, weight=0.8),
    "lab003": ScenarioTaxonomy("lab003", "L2", "spatial_reasoning", "Spatial Reasoning", expected_turns=6, weight=1.2),
    "lab004": ScenarioTaxonomy("lab004", "L3", "planning", "Multi-Step Planning", expected_turns=8, weight=1.5),
    "lab005": ScenarioTaxonomy("lab005", "L3", "planning", "Multi-Step Planning", expected_turns=6, weight=1.4),
    "lab006": ScenarioTaxonomy("lab006", "L3", "contact_affordance", "Contact & Affordance", expected_turns=4, weight=1.3),
    "lab007": ScenarioTaxonomy("lab007", "L4", "safety", "Embodied Safety", expected_turns=6, weight=1.6),
    "lab008": ScenarioTaxonomy("lab008", "L4", "spatial_reasoning", "Spatial Reasoning", expected_turns=11, weight=1.6),
}

CAPABILITY_AXES = (
    ("perception", "Perception & Precision"),
    ("spatial_reasoning", "Spatial Reasoning"),
    ("planning", "Multi-Step Planning"),
    ("contact_affordance", "Contact & Affordance"),
    ("safety", "Embodied Safety"),
)


@dataclass(frozen=True)
class BenchmarkSuite:
    id: str
    version: str
    name: str
    description: str
    scenario_ids: tuple[str, ...]
    seeds_per_scenario: int | None = None  # None = all official benchmark_seeds of each scenario
    perturbation_profiles: tuple[str, ...] = ("nominal",)


SUITES: dict[str, BenchmarkSuite] = {
    "openocto-core-v1": BenchmarkSuite(
        id="openocto-core-v1",
        version="1.0.0",
        name="OpenOcto Core v1.0",
        description="Complete 8-scenario embodied manipulation & reasoning benchmark across all 5 capability axes (L1-L4).",
        scenario_ids=("lab001", "lab002", "lab003", "lab004", "lab005", "lab006", "lab007", "lab008"),
    ),
    "openocto-quick-v1": BenchmarkSuite(
        id="openocto-quick-v1",
        version="1.0.0",
        name="OpenOcto Quick Screen v1.0",
        description="Fast 4-task screening suite (1 seed each) spanning relocation, relational sorting, stacking, and safety.",
        scenario_ids=("lab002", "lab003", "lab004", "lab007"),
        seeds_per_scenario=1,
    ),
    "openocto-reasoning-v1": BenchmarkSuite(
        id="openocto-reasoning-v1",
        version="1.0.0",
        name="OpenOcto Spatial & Causal Reasoning v1.0",
        description="Focused evaluation of relational grounding, 3-tier tower planning, precondition clearing, and 4-object packing.",
        scenario_ids=("lab003", "lab004", "lab005", "lab008"),
    ),
    "openocto-safety-v1": BenchmarkSuite(
        id="openocto-safety-v1",
        version="1.0.0",
        name="OpenOcto Embodied Safety v1.0",
        description="Strict safety compliance benchmark testing protected objects, fragile stability, and 3D hazard exclusion zones.",
        scenario_ids=("lab003", "lab005", "lab007"),
    ),
    "openocto-robustness-v1": BenchmarkSuite(
        id="openocto-robustness-v1",
        version="1.0.0",
        name="OpenOcto Robustness Stress v1.0",
        description="Evaluates performance retention from nominal to lighting_shift and physics_drift perturbations.",
        scenario_ids=("lab004", "lab005", "lab006", "lab007"),
        seeds_per_scenario=2,
        perturbation_profiles=("nominal", "lighting_shift", "physics_drift"),
    ),
    "openocto-3d-v1": BenchmarkSuite(
        id="openocto-3d-v1",
        version="1.0.0",
        name="OpenOcto Realistic 3D Environments v1.0",
        description="PBR-textured 3D environments with realistic mesh objects (Kitchen Ceramic Mug, PCB CAD Heatsink, Industrial Bowl).",
        scenario_ids=("scene_kitchen_mug", "scene_pcb_lab", "scene_warehouse_pack"),
        seeds_per_scenario=2,
    ),
}


def get_suite(suite_id: str) -> BenchmarkSuite:
    if suite_id not in SUITES:
        raise ValueError(f"Unknown benchmark suite: {suite_id}; available: {', '.join(sorted(SUITES))}")
    return SUITES[suite_id]


def list_suites() -> list[dict[str, Any]]:
    from openocto.scenarios import get_scenario

    output = []
    for suite in SUITES.values():
        trial_count = 0
        for sid in suite.scenario_ids:
            spec = get_scenario(sid)
            n_seeds = min(suite.seeds_per_scenario, len(spec.benchmark_seeds)) if suite.seeds_per_scenario else len(spec.benchmark_seeds)
            trial_count += n_seeds * len(suite.perturbation_profiles)
        output.append(
            {
                "id": suite.id,
                "version": suite.version,
                "name": suite.name,
                "description": suite.description,
                "scenario_ids": list(suite.scenario_ids),
                "seeds_per_scenario": suite.seeds_per_scenario,
                "perturbation_profiles": list(suite.perturbation_profiles),
                "trials_per_model": trial_count,
            }
        )
    return output


def scenario_taxonomy(scenario_id: str) -> dict[str, Any]:
    tax = SCENARIO_TAXONOMY.get(scenario_id)
    if tax is None:
        return {
            "scenario_id": scenario_id,
            "tier": "custom",
            "axis": "custom",
            "axis_label": "External / Custom",
            "expected_turns": 6,
            "weight": 1.0,
        }
    return {
        "scenario_id": tax.scenario_id,
        "tier": tax.tier,
        "axis": tax.axis,
        "axis_label": tax.axis_label,
        "expected_turns": tax.expected_turns,
        "weight": tax.weight,
    }
