"""Built-ins and explicitly selected external scenarios share one registry."""
from .base import ScenarioSpec

DEFAULT_SCENARIO_ID = "lab001"
_SCENARIOS: dict[str, ScenarioSpec] = {}
_loaded = False


def _insert(scenario: ScenarioSpec) -> None:
    if not isinstance(scenario, ScenarioSpec):
        raise TypeError("Register a ScenarioSpec")
    if scenario.id in _SCENARIOS:
        raise ValueError(f"Scenario already registered: {scenario.id}")
    _SCENARIOS[scenario.id] = scenario


def register_scenario(scenario: ScenarioSpec) -> None:
    _load_builtins()
    _insert(scenario)


def _load_builtins():
    global _loaded
    if not _loaded:
        from .lab001 import SCENARIO as lab001
        from .lab002 import SCENARIO as lab002
        from .lab003 import SCENARIO as lab003
        from .lab004 import SCENARIO as lab004
        from .lab005 import SCENARIO as lab005
        from .lab006 import SCENARIO as lab006
        from .lab007 import SCENARIO as lab007
        from .lab008 import SCENARIO as lab008
        for spec in (lab001, lab002, lab003, lab004, lab005, lab006, lab007, lab008):
            _insert(spec)
        _loaded = True
        from openocto.scenes.presets import register_builtin_3d_scenes
        register_builtin_3d_scenes()


def get_scenario(scenario_id: str = DEFAULT_SCENARIO_ID) -> ScenarioSpec:
    _load_builtins()
    if not isinstance(scenario_id, str):
        raise ValueError("Scenario ID must be a string")
    try:
        return _SCENARIOS[scenario_id]
    except KeyError:
        raise ValueError(f"Unknown scenario: {scenario_id}; available: {', '.join(sorted(_SCENARIOS))}") from None


def list_scenarios() -> tuple[ScenarioSpec, ...]:
    _load_builtins()
    return tuple(_SCENARIOS[key] for key in sorted(_SCENARIOS))


__all__ = ["ScenarioSpec", "DEFAULT_SCENARIO_ID", "get_scenario", "list_scenarios", "register_scenario"]
