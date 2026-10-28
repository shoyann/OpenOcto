"""One entry point for setup diagnostics, local operation and evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys

from openocto.config import BENCHMARK_INSTRUCTION, Settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openocto", description="OpenOcto LAB-001 • real MuJoCo / Inspect Robots")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Read-only environment diagnostic")
    doctor.add_argument("--output", type=Path)
    verify = sub.add_parser("verify", help="Verify an experiment's artifact manifest and event chain")
    verify.add_argument("run_dir", type=Path)
    replay = sub.add_parser("replay", help="Open an actual Rerun recording in its native viewer")
    replay.add_argument("recording", type=Path)
    serve = sub.add_parser("serve", help="Launch local control dashboard")
    serve.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost", "::1"])
    serve.add_argument("--port", default=8765, type=int)
    serve.add_argument("--viewer", action="store_true", help="Open MuJoCo's native interactive 3D viewer")
    for name in ("run", "benchmark", "engineering"):
        command = sub.add_parser(name, help={"run": "Run one live GPT episode", "benchmark": "Run exactly ten fixed-seed GPT trials", "engineering": "Run a deterministic physics diagnostic; no API calls"}[name])
        command.add_argument("--model")
        command.add_argument("--output-dir", type=Path)
        command.add_argument("--budget", type=int)
        command.add_argument("--viewer", action="store_true")
        if name != "benchmark":
            command.add_argument("--seed", default=1000, type=int)
        if name == "run":
            command.add_argument("--mode", default="sandbox", choices=["sandbox", "benchmark"])
            command.add_argument("--instruction", default=BENCHMARK_INSTRUCTION)
    return parser


def main() -> int:
    args = _parser().parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("RERUN_ANALYTICS_ENABLED", "false")
    if args.command == "verify":
        from openocto.reporting.recorder import verify_run
        result = verify_run(args.run_dir)
        print(json.dumps(result, indent=2))
        return 0 if result.get("valid") else 1
    if args.command == "replay":
        recording = args.recording.resolve(strict=True)
        if recording.suffix != ".rrd":
            raise ValueError("Replay requires an actual .rrd recording")
        binary = shutil.which("rerun")
        if binary is None and Path(sys.executable).with_name("rerun").is_file():
            binary = str(Path(sys.executable).with_name("rerun"))
        if binary is None:
            raise RuntimeError("Rerun is missing; run bash scripts/setup.sh")
        return subprocess.call([binary, str(recording)])
    if args.command == "doctor":
        from openocto.diagnostics import write_diagnostics
        print(json.dumps(write_diagnostics(args.output), indent=2))
        return 0
    if args.command == "serve":
        import uvicorn
        from openocto.ui.app import create_app
        if args.viewer:
            os.environ["OPENOCTO_VIEWER"] = "true"
        uvicorn.run(create_app(), host=args.host, port=args.port, access_log=False)
        return 0
    overrides = {}
    for key in ("model", "output_dir", "seed"):
        if getattr(args, key, None) is not None:
            overrides[key] = getattr(args, key)
    if args.budget is not None:
        overrides["control_step_budget"] = args.budget
    if args.viewer:
        overrides["viewer"] = True
    overrides["mode"] = args.mode if args.command == "run" else args.command
    if args.command == "run":
        overrides["instruction"] = args.instruction
    settings = Settings.from_env(**overrides)
    from openocto.evaluation.runner import RunControl, run_benchmark, run_episode
    control = RunControl()
    def cancel(signum, frame):
        control.cancel()
    signal.signal(signal.SIGINT, cancel)
    signal.signal(signal.SIGTERM, cancel)
    if args.command == "benchmark":
        result = run_benchmark(settings, control=control)
    else:
        result = run_episode(settings, control=control)
    print(json.dumps(result, indent=2, default=str))
    if result.get("status") == "blocked" or result.get("acceptance") == "blocked_or_not_verified":
        return 2
    if result.get("status") in ("technical_abort", "cancelled", "interrupted", "safety_abort"):
        return 3
    if result.get("status") in ("task_failure", "budget_exhausted"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
