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

from openocto.config import Settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openocto", description="OpenOcto scenarios • real physics / Inspect Robots")
    parser.add_argument("--plugin", action="append", default=[], metavar="DISTRIBUTION:ENTRYPOINT",
                        help="Explicitly trust and load an installed scenario entry point (repeatable)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scenarios", help="List registered scenarios, capabilities and benchmark protocols")
    sub.add_parser("plugins", help="List installed scenario entry point metadata without importing plugins")
    validate = sub.add_parser("validate-scenario", help="Validate a selected scenario contract; no API calls")
    validate.add_argument("scenario_id", help="Registered scenario identifier")
    validate.add_argument("--physics", action="store_true", help="Construct/reset the actual embodiment and capture physics identity; requires rendering")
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
    serve.add_argument("--scenario", dest="scenario_id", help="Initial scenario identifier")
    for name in ("run", "benchmark", "engineering"):
        command = sub.add_parser(name, help={"run": "Run one live GPT episode", "benchmark": "Run the selected scenario's fixed-seed GPT protocol", "engineering": "Run a deterministic physics diagnostic; no API calls"}[name])
        command.add_argument("--scenario", dest="scenario_id", help="Registered scenario identifier (default: lab001)")
        command.add_argument("--model")
        command.add_argument("--output-dir", type=Path)
        command.add_argument("--budget", type=int)
        command.add_argument("--viewer", action="store_true")
        if name != "benchmark":
            command.add_argument("--seed", type=int, help="Layout seed; defaults to the selected scenario's first seed")
        if name == "run":
            command.add_argument("--mode", default="sandbox", choices=["sandbox", "benchmark"])
            command.add_argument("--instruction", help="Task instruction; defaults to the selected scenario")
    for command in sub.choices.values():
        command.add_argument("--plugin", dest="command_plugins", action="append", default=[],
                             metavar="DISTRIBUTION:ENTRYPOINT", help="Explicit trusted scenario entry point (repeatable)")
    return parser


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("RERUN_ANALYTICS_ENABLED", "false")
    from openocto.scenarios.plugins import (
        ScenarioPluginError, available_scenario_plugins, environment_plugin_selectors,
        load_scenario_plugins, scenario_plugin_provenance,
    )
    if args.command == "plugins":
        print(json.dumps(available_scenario_plugins(), indent=2))
        return 0
    try:
        load_scenario_plugins((*environment_plugin_selectors(), *args.plugin, *args.command_plugins))
    except ScenarioPluginError as exc:
        parser.error(str(exc))
    if args.command == "validate-scenario":
        from openocto.scenarios import get_scenario
        try:
            settings = Settings.from_env(scenario_id=args.scenario_id, allow_paid_api=False)
            scenario = get_scenario(settings.scenario_id)
            if scenario.physics_configuration_factory is None:
                raise ValueError("Scenario requires a physics_configuration_factory")
            result = {"valid": True, "validation": "static_contract", "scenario": scenario.public_dict(),
                      "resolved_settings": settings.public_dict(),
                      "plugin": scenario_plugin_provenance(scenario.id)}
            if args.physics:
                from inspect_robots import Scene
                body = scenario.create_embodiment(settings, checkpoint=lambda: None, on_capture=None)
                try:
                    body.reset(Scene(id=f"{scenario.id}-preflight", instruction=settings.instruction, init_seed=settings.seed))
                    result["physics_fingerprint"] = scenario.capture_physics_fingerprint(body)
                    result["validation"] = "physical_preflight_not_task_trial"
                finally:
                    body.close()
            print(json.dumps(result, indent=2))
            return 0
        except Exception as exc:
            print(json.dumps({"valid": False, "scenario_id": args.scenario_id, "error": str(exc)}), file=sys.stderr)
            return 2
    if args.command == "scenarios":
        from openocto.scenarios import list_scenarios
        print(json.dumps([scenario.public_dict() for scenario in list_scenarios()], indent=2))
        return 0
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
        return subprocess.call([binary, "--bind", "127.0.0.1", str(recording)])
    if args.command == "doctor":
        from openocto.diagnostics import write_diagnostics
        print(json.dumps(write_diagnostics(args.output), indent=2))
        return 0
    if args.command == "serve":
        import uvicorn
        from openocto.ui.app import DashboardService, create_app
        if args.viewer:
            os.environ["OPENOCTO_VIEWER"] = "true"
        settings = Settings.from_env(**({"scenario_id": args.scenario_id} if args.scenario_id else {}))
        uvicorn.run(create_app(DashboardService(settings)), host=args.host, port=args.port, access_log=False)
        return 0
    overrides = {}
    for key in ("model", "output_dir", "seed", "scenario_id"):
        if getattr(args, key, None) is not None:
            overrides[key] = getattr(args, key)
    if args.budget is not None:
        overrides["control_step_budget"] = args.budget
    if args.viewer:
        overrides["viewer"] = True
    overrides["mode"] = args.mode if args.command == "run" else args.command
    if args.command == "run" and args.instruction is not None:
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
