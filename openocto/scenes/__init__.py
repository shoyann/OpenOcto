"""Universal 3D Scene Importer & Declarative WorldForge for OpenOcto."""
from .mesh_io import MeshStats, prepare_mesh_for_mujoco
from .compiler import (
    SceneBlueprint,
    UniversalSceneWorld,
    import_3d_asset_as_blueprint,
    load_scene_blueprint,
    load_scene_scenario,
    register_scene_from_path,
)
from .presets import BUILTIN_3D_PRESETS, register_builtin_3d_scenes
from .generator import synthesize_scene_from_prompt

__all__ = [
    "MeshStats",
    "prepare_mesh_for_mujoco",
    "SceneBlueprint",
    "UniversalSceneWorld",
    "import_3d_asset_as_blueprint",
    "load_scene_blueprint",
    "load_scene_scenario",
    "register_scene_from_path",
    "BUILTIN_3D_PRESETS",
    "register_builtin_3d_scenes",
    "synthesize_scene_from_prompt",
]
