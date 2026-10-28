"""Verify the built wheel carries all runtime assets, without external downloads."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

wheel = next(Path("dist").glob("openocto-*.whl"))
with tempfile.TemporaryDirectory(prefix="openocto-wheel-") as folder:
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        for required in ("openocto/ui/dashboard.html", "openocto/worlds/assets/panda/panda.xml", "openocto/worlds/assets/panda/LICENSE"):
            assert required in names, required
        archive.extractall(folder)
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from openocto.worlds.lab001 import LabWorld
with LabWorld(seed=1000, render=False) as world:
    for action in world.plan_skill('observe'):
        world.step(action)
    assert world.control_steps == 1
print('Bundled Panda physics step passed')
"""
    result = subprocess.run([sys.executable, "-c", code, folder], text=True, capture_output=True, check=True)
result_data = {"wheel": str(wheel), "files": len(names), "asset_files": sum("/assets/" in name for name in names), "passed": True, "output": result.stdout.strip()}
Path("evidence").mkdir(exist_ok=True)
Path("evidence/distribution-check.json").write_text(json.dumps(result_data, indent=2) + "\n")
print(json.dumps(result_data, indent=2))
