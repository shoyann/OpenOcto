"""Real recording files must be immutable before their manifest is sealed."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from openocto.reporting import verify_run


@pytest.mark.physics
@pytest.mark.rendering
def test_sequential_rerun_files_stay_sealed_after_next_init_and_process_exit(tmp_path):
    pytest.importorskip("rerun")
    code = textwrap.dedent("""
        import hashlib
        import json
        from pathlib import Path
        import sys
        import rerun as rr
        from openocto.config import Settings
        from openocto.evaluation.runner import run_episode
        from openocto.reporting import verify_run

        settings = Settings(mode="engineering", control_step_budget=17, output_dir=sys.argv[1], render_width=320, render_height=240)
        first = run_episode(settings)
        first_path = Path(first["run_dir"])
        before = hashlib.sha256((first_path / "replay.rrd").read_bytes()).hexdigest()
        verify_run(first_path)
        second = run_episode(settings)
        verify_run(first_path)
        verify_run(second["run_dir"])
        rr.init("unrelated-following-recording")
        assert before == hashlib.sha256((first_path / "replay.rrd").read_bytes()).hexdigest()
        assert first["control_steps"] == second["control_steps"] == 17
        assert first["rerun_finalized"] and second["rerun_finalized"]
        print(json.dumps({"runs": [first["run_dir"], second["run_dir"]], "first_hash": before}))
    """)
    env = {**os.environ, "RERUN_ANALYTICS_ENABLED": "false", **({"MUJOCO_GL": "egl"} if sys.platform.startswith("linux") else {})}
    completed = subprocess.run([sys.executable, "-c", code, str(tmp_path)], env=env, capture_output=True, text=True, timeout=60, check=True)
    payload = json.loads(completed.stdout.splitlines()[-1])
    for run in payload["runs"]:
        assert verify_run(run)["valid"]
    # The child's process exit releases all native SDK references. It must not
    # add a footer or otherwise alter files that were hashed inside that child.
    assert hashlib.sha256((Path(payload["runs"][0]) / "replay.rrd").read_bytes()).hexdigest() == payload["first_hash"]
