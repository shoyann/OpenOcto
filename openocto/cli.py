"""One entry point for setup diagnostics, local operation, multi-model suites, MCP, and evaluation."""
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


def _parse_model_spec(raw: str):
    from openocto.evaluation.suite import ModelSpec

    if raw == "engineering":
        return ModelSpec(model="engineering", provider="auto", mode="engineering", label="engineering")
    if ":" in raw and not raw.startswith(("http://", "https://", "vla://")):
        provider, model = raw.split(":", 1)
        if provider in ("openai", "openai-chat", "anthropic", "gemini", "openrouter", "openai-compat", "vla-http", "auto"):
            return ModelSpec(model=model, provider=provider, mode="benchmark", label=f"{provider}:{model}")
    return ModelSpec(model=raw, provider="auto", mode="benchmark", label=raw)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openocto",
        description="OpenOcto v1.0 · Verifiable LLM + Robot Arm Benchmark Infrastructure",
    )
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="DISTRIBUTION:ENTRYPOINT",
        help="Explicitly trust and load an installed scenario entry point (repeatable)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scenarios", help="List registered scenarios, tiers, capabilities and benchmark protocols")
    sub.add_parser("suites", help="List official benchmark suites and perturbation profiles")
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
    serve = sub.add_parser("serve", help="Launch local OpenOcto Arena & control dashboard")
    serve.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost", "::1"])
    serve.add_argument("--port", default=8765, type=int)
    serve.add_argument("--viewer", action="store_true", help="Open MuJoCo's native interactive 3D viewer")
    serve.add_argument("--scenario", dest="scenario_id", help="Initial scenario identifier")

    for name in ("run", "benchmark", "engineering"):
        command = sub.add_parser(
            name,
            help={
                "run": "Run one live model/VLA episode",
                "benchmark": "Run the selected scenario's fixed-seed benchmark protocol",
                "engineering": "Run a deterministic physics diagnostic; no API calls",
            }[name],
        )
        command.add_argument("--scenario", dest="scenario_id", help="Registered scenario identifier (default: lab001)")
        command.add_argument("--provider", choices=["auto", "openai", "openai-chat", "anthropic", "gemini", "openrouter", "openai-compat", "vla-http"])
        command.add_argument("--model")
        command.add_argument("--api-base-url", dest="api_base_url")
        command.add_argument("--max-usd", dest="max_usd_budget", type=float, help="Hard USD cost cap for this run")
        command.add_argument("--perturbation", dest="perturbation_profile", choices=["nominal", "lighting_shift", "physics_drift", "camera_jitter", "stress_test"])
        command.add_argument("--multiview", action="store_true", help="Attach auxiliary perspective/wrist camera views")
        command.add_argument("--output-dir", type=Path)
        command.add_argument("--budget", type=int)
        command.add_argument("--viewer", action="store_true")
        if name != "benchmark":
            command.add_argument("--seed", type=int, help="Layout seed; defaults to the selected scenario's first seed")
        if name == "run":
            command.add_argument("--mode", default="sandbox", choices=["sandbox", "benchmark"])
            command.add_argument("--instruction", help="Task instruction; defaults to the selected scenario")

    suite_cmd = sub.add_parser("suite", help="Run a parallel multi-model benchmark suite with resume and USD caps")
    suite_cmd.add_argument("--suite", dest="suite_id", default="openocto-quick-v1", help="Benchmark suite ID")
    suite_cmd.add_argument("--model", dest="models", action="append", default=[], help="Model spec (e.g. engineering, openai:gpt-5.4, anthropic:claude-sonnet-4-6, gemini:gemini-2.5-pro); repeatable")
    suite_cmd.add_argument("--workers", type=int, default=2, help="Parallel worker count")
    suite_cmd.add_argument("--max-usd", dest="max_usd_budget", type=float, help="Hard suite-wide USD cap")
    suite_cmd.add_argument("--seeds", type=int, help="Optional cap on seeds per scenario")
    suite_cmd.add_argument("--perturbation", action="append", default=[], choices=["nominal", "lighting_shift", "physics_drift", "camera_jitter", "stress_test"])
    suite_cmd.add_argument("--output-dir", type=Path, default=Path("runs/suites"))
    suite_cmd.add_argument("--resume", type=Path, help="Resume an existing suite directory from suite_state.json")
    suite_cmd.add_argument("--dry-run", action="store_true", help="Print matrix & estimated USD cost without running")
    suite_cmd.add_argument("--render-width", type=int, default=640)
    suite_cmd.add_argument("--render-height", type=int, default=480)

    lb_cmd = sub.add_parser("leaderboard", help="Compute verified multi-model leaderboard and optional static HTML/SVG export")
    lb_cmd.add_argument("runs_dir", nargs="?", type=Path, default=Path("runs"))
    lb_cmd.add_argument("--export", type=Path, help="Export static leaderboard.html, leaderboard.json, and badge.svg to directory")
    lb_cmd.add_argument("--no-engineering", action="store_true", help="Exclude deterministic engineering references")
    lb_cmd.add_argument("--no-assistant", action="store_true", help="Exclude external assistant sessions")

    ds_cmd = sub.add_parser("export-dataset", help="Export verified runs to SFT JSONL, DPO preference pairs, or LeRobot Parquet")
    ds_cmd.add_argument("runs_dir", type=Path)
    ds_cmd.add_argument("--format", required=True, choices=["sft", "dpo", "lerobot"])
    ds_cmd.add_argument("--output", type=Path, required=True)
    ds_cmd.add_argument("--include-failures", action="store_true", help="For LeRobot export, include non-passing episodes")

    cert_cmd = sub.add_parser("certify", help="Package verified runs into a tamper-evident .zip cryptographic proof bundle")
    cert_cmd.add_argument("run_dirs", nargs="+", type=Path)
    cert_cmd.add_argument("--output", type=Path, required=True)
    cert_cmd.add_argument("--include-videos", action="store_true")

    vb_cmd = sub.add_parser("verify-bundle", help="Independently verify a tamper-evident OpenOcto proof bundle (.zip)")
    vb_cmd.add_argument("bundle", type=Path)

    mcp_cmd = sub.add_parser("mcp", help="Run native Model Context Protocol (MCP) JSON-RPC 2.0 stdio server")
    mcp_cmd.add_argument("--port", type=int, default=8765, help="Loopback OpenOcto workbench port")

    for command in sub.choices.values():
        command.add_argument(
            "--plugin",
            dest="command_plugins",
            action="append",
            default=[],
            metavar="DISTRIBUTION:ENTRYPOINT",
            help="Explicit trusted scenario entry point (repeatable)",
        )
    return parser


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("RERUN_ANALYTICS_ENABLED", "false")
    from openocto.scenarios.plugins import (
        ScenarioPluginError,
        available_scenario_plugins,
        environment_plugin_selectors,
        load_scenario_plugins,
        scenario_plugin_provenance,
    )

    if args.command == "plugins":
        print(json.dumps(available_scenario_plugins(), indent=2))
        return 0
    try:
        load_scenario_plugins((*environment_plugin_selectors(), *args.plugin, *args.command_plugins))
    except ScenarioPluginError as exc:
        parser.error(str(exc))

    if args.command == "suites":
        from openocto.scenarios.suites import list_suites
        from openocto.worlds.perturbations import list_perturbation_profiles

        print(json.dumps({"suites": list_suites(), "perturbations": list_perturbation_profiles()}, indent=2))
        return 0

    if args.command == "validate-scenario":
        from openocto.scenarios import get_scenario

        try:
            settings = Settings.from_env(scenario_id=args.scenario_id, allow_paid_api=False)
            scenario = get_scenario(settings.scenario_id)
            if scenario.physics_configuration_factory is None:
                raise ValueError("Scenario requires a physics_configuration_factory")
            result = {
                "valid": True,
                "validation": "static_contract",
                "scenario": scenario.public_dict(),
                "resolved_settings": settings.public_dict(),
                "plugin": scenario_plugin_provenance(scenario.id),
            }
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
        from openocto.scenarios.suites import scenario_taxonomy

        print(json.dumps([{**scenario.public_dict(), "taxonomy": scenario_taxonomy(scenario.id)} for scenario in list_scenarios()], indent=2))
        return 0

    if args.command == "verify":
        from openocto.reporting.recorder import verify_run

        result = verify_run(args.run_dir)
        print(json.dumps(result, indent=2))
        return 0 if result.get("valid") else 1

    if args.command == "certify":
        from openocto.analytics.leaderboard import export_evidence_bundle

        result = export_evidence_bundle(args.run_dirs, args.output, include_videos=args.include_videos)
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "verify-bundle":
        from openocto.analytics.leaderboard import verify_evidence_bundle

        try:
            result = verify_evidence_bundle(args.bundle)
            print(json.dumps(result, indent=2))
            return 0
        except Exception as exc:
            print(json.dumps({"valid": False, "error": str(exc)}), file=sys.stderr)
            return 1

    if args.command == "leaderboard":
        from openocto.analytics.leaderboard import build_leaderboard, export_leaderboard

        if args.export:
            result = export_leaderboard(
                args.runs_dir,
                args.export,
                include_engineering=not args.no_engineering,
                include_assistant=not args.no_assistant,
            )
            print(json.dumps({k: v for k, v in result.items() if k != "leaderboard"}, indent=2))
            return 0
        board = build_leaderboard(
            args.runs_dir,
            include_engineering=not args.no_engineering,
            include_assistant=not args.no_assistant,
        )
        print(json.dumps(board, indent=2))
        return 0

    if args.command == "export-dataset":
        from openocto.datasets import export_dpo_dataset, export_lerobot_dataset, export_sft_dataset

        if args.format == "sft":
            res = export_sft_dataset(args.runs_dir, args.output)
        elif args.format == "dpo":
            res = export_dpo_dataset(args.runs_dir, args.output)
        else:
            res = export_lerobot_dataset(args.runs_dir, args.output, success_only=not args.include_failures)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "mcp":
        from openocto.mcp import serve_stdio

        return serve_stdio(port=args.port)

    if args.command == "suite":
        from openocto.evaluation.runner import RunControl
        from openocto.evaluation.suite import SuiteConfig, estimate_suite, run_suite

        model_specs = tuple(_parse_model_spec(m) for m in (args.models or ["engineering"]))
        allow_paid = os.environ.get("OPENOCTO_ALLOW_PAID_API", "").lower() in ("1", "true", "yes")
        cfg = SuiteConfig(
            suite_id=args.suite_id,
            models=model_specs,
            output_dir=args.output_dir,
            workers=args.workers,
            max_usd_budget=args.max_usd_budget,
            allow_paid_api=allow_paid,
            render_width=args.render_width,
            render_height=args.render_height,
            seeds_override=args.seeds,
            perturbation_override=tuple(args.perturbation) if args.perturbation else None,
            resume_dir=args.resume,
        )
        if args.dry_run:
            print(json.dumps(estimate_suite(cfg), indent=2))
            return 0
        control = RunControl()
        signal.signal(signal.SIGINT, lambda *_: control.cancel())
        signal.signal(signal.SIGTERM, lambda *_: control.cancel())
        summary = run_suite(cfg, control=control)
        print(json.dumps(summary, indent=2, default=str))
        return 0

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
    for key in ("model", "provider", "api_base_url", "max_usd_budget", "perturbation_profile", "output_dir", "seed", "scenario_id"):
        if getattr(args, key, None) is not None:
            overrides[key] = getattr(args, key)
    if args.budget is not None:
        overrides["control_step_budget"] = args.budget
    if args.viewer:
        overrides["viewer"] = True
    if getattr(args, "multiview", False):
        overrides["multiview"] = True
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
