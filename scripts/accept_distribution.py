"""Install built wheels into a fresh environment and record real CLI acceptance.

Run with Python 3.11 on a machine with a working MuJoCo renderer. This script
never calls a model API. Every command/output and every physical trial is kept;
an existing destination is refused. Browser acceptance is a separate check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--plugin-wheel", type=Path, required=True)
    parser.add_argument("--plugin", required=True, help="DISTRIBUTION:ENTRYPOINT")
    parser.add_argument("--external-scenario", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uv", default="uv")
    parser.add_argument("--offline", action="store_true", help="Use only the existing uv package cache")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    wheel, plugin_wheel = args.wheel.resolve(strict=True), args.plugin_wheel.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "workspace"
    workspace.mkdir()
    env = dict(os.environ)
    for key in list(env):
        if key.startswith("OPENOCTO_") or key in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "OPENAI_API_KEY"}:
            env.pop(key)
    env.update(MUJOCO_GL="egl", RERUN_ANALYTICS_ENABLED="false", OPENOCTO_ALLOW_PAID_API="false",
               OPENOCTO_RUN_LIVE_TESTS="0", OPENAI_API_KEY="")
    commands, trials = [], []
    summary = {
        "schema": "openocto-clean-install-acceptance-v1", "paid_model_api_calls": 0,
        "browser_walkthrough": "separate_acceptance_required", "commands": commands, "trials": trials,
        "distributions": [{"file": item.name, "sha256": hashlib.sha256(item.read_bytes()).hexdigest()}
                          for item in (wheel, plugin_wheel)],
    }

    def save() -> None:
        (output / "acceptance.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def execute(name: str, command: list[str], *, cwd: Path = workspace) -> str:
        start = time.monotonic()
        process = subprocess.run(command, cwd=cwd, env=env, text=True, capture_output=True, check=False)
        (output / f"{name}.stdout.txt").write_text(process.stdout, encoding="utf-8")
        (output / f"{name}.stderr.txt").write_text(process.stderr, encoding="utf-8")
        commands.append({"name": name, "argv": command, "cwd": str(cwd), "exit_code": process.returncode,
                         "wall_seconds": time.monotonic() - start})
        save()
        print(json.dumps({"command": name, "exit_code": process.returncode}), flush=True)
        if process.returncode:
            raise RuntimeError(f"{name} failed; retained stdout/stderr in {output}")
        return process.stdout

    try:
        locked = output / "requirements.txt"
        offline = ["--offline"] if args.offline else []
        execute("export-lock", [args.uv, "export", "--frozen", "--no-dev", "--no-emit-project",
                                "--format", "requirements-txt", "--output-file", str(locked), *offline], cwd=root)
        venv = output / "venv"
        execute("create-environment", [args.uv, "venv", "--python", "3.11.15", str(venv), *offline])
        python = venv / "bin" / "python"
        execute("install-locked-dependencies", [args.uv, "pip", "install", "--python", str(python),
                                                "--require-hashes", "-r", str(locked), *offline])
        execute("install-core-wheel", [args.uv, "pip", "install", "--python", str(python),
                                       "--no-deps", str(wheel), *offline])
        execute("assert-isolation", [str(python), "-I", "-c",
                "import openocto,sys; from pathlib import Path; "
                "assert Path(openocto.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()); "
                "print(openocto.__version__); print(openocto.__file__)"])
        cli = [str(python), "-I", "-m", "openocto.cli"]
        execute("doctor", [*cli, "doctor", "--output", str(output / "doctor.json")])
        builtin = json.loads(execute("builtin-scenarios", [*cli, "scenarios"]))
        assert {item["id"] for item in builtin} == {"lab001", "lab002", "lab003"}
        execute("install-external-wheel", [args.uv, "pip", "install", "--python", str(python),
                                           "--no-deps", str(plugin_wheel), *offline])
        unselected = json.loads(execute("plugins-not-autoloaded", [*cli, "scenarios"]))
        assert args.external_scenario not in {item["id"] for item in unselected}
        enabled_cli = [*cli, "--plugin", args.plugin]
        discovered = json.loads(execute("enabled-scenarios", [*enabled_cli, "scenarios"]))
        assert args.external_scenario in {item["id"] for item in discovered}
        execute("external-preflight", [*enabled_cli, "validate-scenario", args.external_scenario, "--physics"])
        # All LAB-003 protocol seeds; one real regression trial for each old lab
        # and the independently packaged example. No retries or filtered results.
        cases = [("lab001", 1000), ("lab002", 2000)]
        cases.extend(("lab003", seed) for seed in next(s for s in builtin if s["id"] == "lab003")["benchmark_seeds"])
        external = next(s for s in discovered if s["id"] == args.external_scenario)
        cases.append((args.external_scenario, external["benchmark_seeds"][0]))
        for scenario, seed in cases:
            name = f"{scenario}-{seed}"
            actual_cli = enabled_cli if scenario == args.external_scenario else cli
            result = json.loads(execute(name, [*actual_cli, "engineering", "--scenario", scenario,
                                               "--seed", str(seed), "--output-dir", str(workspace / "runs")]))
            run_dir = Path(result["run_dir"])
            verification = json.loads(execute(f"{name}-verify", [*cli, "verify", str(run_dir)]))
            execute(f"{name}-replay-verify", [str(venv / "bin" / "rerun"), "rrd", "verify", str(run_dir / "replay.rrd")])
            trials.append({"scenario_id": scenario, "seed": seed, "result": result, "verification": verification})
            save()
            assert result["success"] is True and result["control_steps"] > 0
            assert result["physics_configuration_unchanged"] is True
            assert result["physics_fingerprint"]["sha256"] == result["physics_fingerprint_final_sha256"]
        summary["passed"] = True
    except Exception as exc:
        summary.update(passed=False, error=f"{type(exc).__name__}: {exc}")
        save()
        raise
    save()
    print(json.dumps({"passed": True, "trials": len(trials), "evidence": str(output)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
