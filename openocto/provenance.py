"""Content fingerprints make editable checkouts and vendored assets identifiable."""
from __future__ import annotations

import hashlib
from pathlib import Path


def content_fingerprints(scenario=None) -> dict:
    root = Path(__file__).parent
    source, assets = hashlib.sha256(), hashlib.sha256()
    source_count = asset_count = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(root)
        is_asset = "assets" in relative.parts
        if not is_asset and path.suffix not in {".py", ".html"}:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        target = assets if is_asset else source
        target.update(f"{relative.as_posix()}\0{digest}\n".encode())
        if is_asset:
            asset_count += 1
        else:
            source_count += 1
    result = {"source_sha256": source.hexdigest(), "source_files": source_count,
              "asset_sha256": assets.hexdigest(), "asset_files": asset_count}
    if scenario is not None:
        from openocto.scenarios.plugins import scenario_plugin_provenance
        external = scenario_plugin_provenance(scenario.id)
        if external is not None:
            result["external_scenario"] = external
    return result
