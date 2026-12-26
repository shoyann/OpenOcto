"""One entry point for setup diagnostics, local operation, multi-model suites, MCP, and evaluation."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import shlex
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
        description="OpenOcto v1.0.1 · Verifiable LLM + Robot Arm Benchmark Infrastructure",
    )
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="DISTRIBUTION:ENTRYPOINT",
        help="Explicitly trust and load an installed scenario entry point (repeatable)",
    )
    parser.add_argument(
        "--scene",
        action="append",
        default=[],
        metavar="PATH",
        help="Load a custom 3D scene (.json blueprint, .xml MJCF, or .glb/.gltf/.obj/.stl asset; repeatable)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scenarios", help="List registered scenarios, tiers, capabilities and benchmark protocols")
    sub.add_parser("suites", help="List official benchmark suites and perturbation profiles")
    sub.add_parser("robots", help="List registered robot arm embodiments and hardware specifications")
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
        command.add_argument("--max-usd", dest="max_usd_budget", type=float, help="Shared estimated USD limit for the full run or fixed-seed batch")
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
    suite_cmd.add_argument("--models", dest="model_list", help="Comma-separated model specs (e.g. for CI dry runs)")
    suite_cmd.add_argument("--workers", type=int, default=2, help="Parallel worker count")
    suite_cmd.add_argument("--max-usd", dest="max_usd_budget", type=float, help="Shared estimated USD limit for the suite")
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

    imp_cmd = sub.add_parser("import-scene", help="Import any .glb/.gltf/.obj/.stl/.xml/.json 3D asset or scene, mount Panda, and verify MuJoCo physics")
    imp_cmd.add_argument("asset", type=Path, help="Path to 3D mesh (.glb/.gltf/.obj/.stl), MuJoCo MJCF (.xml), or OpenOcto scene (.json)")
    imp_cmd.add_argument("--id", dest="scene_id", help="Custom lowercase scenario ID")
    imp_cmd.add_argument("--name", help="Human-readable scene title")
    imp_cmd.add_argument("--instruction", help="Task instruction for agents")
    imp_cmd.add_argument("--surface", default="oak_wood", choices=["oak_wood", "white_marble", "brushed_steel", "esd_mat", "dark_slate", "cardboard", "ceramic_speckle"])
    imp_cmd.add_argument("--size", type=float, default=0.064, help="Target max dimension in metres for raw mesh imports (default: 0.064m)")
    imp_cmd.add_argument("--output-dir", type=Path, help="Output directory for normalized blueprint and preview PNGs")
    imp_cmd.add_argument("--preview", action="store_true", help="Render overhead and 3/4 perspective PNG previews after compiling physics")

    gen_cmd = sub.add_parser("generate-scene", help="Generate a runnable 3D physical benchmark scene from a natural-language prompt (Chinese or English)")
    gen_cmd.add_argument("prompt", help="Natural-language scene & task description")
    gen_cmd.add_argument("--id", dest="scene_id", help="Custom lowercase scenario ID")
    gen_cmd.add_argument("--name", help="Human-readable scene title")
    gen_cmd.add_argument("--output-dir", type=Path, help="Output directory for generated blueprint and previews")
    gen_cmd.add_argument("--preview", action="store_true", help="Render multi-camera PNG previews after compiling physics")

    for command in sub.choices.values():
        command.add_argument(
            "--plugin",
            dest="command_plugins",
            action="append",
            default=[],
            metavar="DISTRIBUTION:ENTRYPOINT",
            help="Explicit trusted scenario entry point (repeatable)",
        )
        command.add_argument(
            "--scene",
            dest="command_scenes",
            action="append",
            default=[],
            metavar="PATH",
            help="Load a custom 3D scene (.json, .xml, .glb, .gltf, .obj, .stl; repeatable)",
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
    for scene_path in (*args.scene, *getattr(args, "command_scenes", ())):
        from openocto.scenes import register_scene_from_path
        try:
            register_scene_from_path(scene_path, overwrite=True)
        except Exception as exc:
            parser.error(f"Cannot load 3D scene {scene_path}: {exc}")

    if args.command == "import-scene":
        from PIL import Image
        from openocto.scenes import import_3d_asset_as_blueprint, load_scene_scenario

        bp, bp_file = import_3d_asset_as_blueprint(
            args.asset,
            scene_id=args.scene_id,
            name=args.name,
            instruction=args.instruction,
            surface_material=args.surface,
            target_size_m=args.size,
            output_dir=args.output_dir,
        )
        spec = load_scene_scenario(bp, base_dir=bp_file.parent)
        settings = Settings(mode="engineering").model_copy(update={
            "scenario_id": spec.id, "seed": spec.benchmark_seeds[0], "instruction": spec.instruction,
            "physics_dt": spec.physics_dt, "control_step_budget": spec.control_step_budget,
        })
        body = spec.create_embodiment(settings, checkpoint=lambda: None, on_capture=None)
        previews: dict[str, str] = {}
        try:
            from inspect_robots import Scene as InspectScene
            body.reset(InspectScene(id=f"{spec.id}-import", instruction=bp.instruction, init_seed=bp.benchmark_seeds[0]))
            fp = spec.capture_physics_fingerprint(body)
            if args.preview:
                views = body.world.observe_multiview()
                for cam_name, img in views.items():
                    out_png = bp_file.parent / f"{bp.id}_{cam_name}.png"
                    Image.fromarray(img).save(out_png, format="PNG")
                    previews[cam_name] = str(out_png)
        finally:
            body.close()
        print(
            json.dumps(
                {
                    "valid": True,
                    "scenario_id": bp.id,
                    "blueprint_path": str(bp_file),
                    "physics_fingerprint_sha256": fp["sha256"],
                    "previews": previews,
                    "run_command": shlex.join(["openocto", "--scene", str(bp_file), "serve", "--scenario", bp.id]),
                },
                indent=2,
            )
        )
        return 0

    if args.command == "suites":
        from openocto.scenarios.suites import list_suites
        from openocto.worlds.perturbations import list_perturbation_profiles

        print(json.dumps({"suites": list_suites(), "perturbations": list_perturbation_profiles()}, indent=2))
        return 0

    if args.command == "robots":
        from openocto.robots import list_robots

        print(json.dumps(list_robots(), indent=2))
        return 0

    if args.command == "generate-scene":
        from PIL import Image
        from openocto.scenes import load_scene_scenario, synthesize_scene_from_prompt

        bp = synthesize_scene_from_prompt(args.prompt, scene_id=args.scene_id, name=args.name)
        out_dir = (args.output_dir or Path("runs/imported_scenes")).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        bp_file = out_dir / f"{bp.id}.scene.json"
        bp_file.write_text(json.dumps(bp.model_dump(by_alias=True, mode="json"), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        spec = load_scene_scenario(bp, base_dir=out_dir)
        settings = Settings(mode="engineering").model_copy(update={
            "scenario_id": spec.id, "seed": spec.benchmark_seeds[0], "instruction": spec.instruction,
            "physics_dt": spec.physics_dt, "control_step_budget": spec.control_step_budget,
        })
        body = spec.create_embodiment(settings, checkpoint=lambda: None, on_capture=None)
        previews: dict[str, str] = {}
        try:
            from inspect_robots import Scene as InspectScene
            body.reset(InspectScene(id=f"{spec.id}-gen", instruction=bp.instruction, init_seed=bp.benchmark_seeds[0]))
            fp = spec.capture_physics_fingerprint(body)
            if args.preview:
                for cam_name, img in body.world.observe_multiview().items():
                    p = out_dir / f"{bp.id}_{cam_name}.png"
                    Image.fromarray(img).save(p, format="PNG")
                    previews[cam_name] = str(p)
        finally:
            body.close()
        print(
            json.dumps(
                {
                    "valid": True,
                    "scenario_id": bp.id,
                    "blueprint_path": str(bp_file),
                    "physics_fingerprint_sha256": fp["sha256"],
                    "previews": previews,
                    "run_command": shlex.join(["openocto", "--scene", str(bp_file), "serve", "--scenario", bp.id]),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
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

        if args.max_usd_budget is not None and (not math.isfinite(args.max_usd_budget) or not 0 < args.max_usd_budget <= 10000):
            parser.error("--max-usd must be finite and in (0, 10000]")
        models = list(args.models)
        if args.model_list is not None:
            names = [name.strip() for name in args.model_list.split(",")]
            if not all(names):
                parser.error("--models requires nonempty comma-separated model specs")
            models.extend(names)
        model_specs = tuple(_parse_model_spec(m) for m in (models or ["engineering"]))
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
            estimate = estimate_suite(cfg)
            print(json.dumps(estimate, indent=2))
            if args.max_usd_budget is not None and (
                estimate["exceeds_budget"] or not all(m["pricing_known"] for m in estimate["models"])
            ):
                return 2
            return 0
        control = RunControl()
        signal.signal(signal.SIGINT, lambda *_: control.cancel())
        signal.signal(signal.SIGTERM, lambda *_: control.cancel())
        summary = run_suite(cfg, control=control)
        print(json.dumps(summary, indent=2, default=str))
        if summary.get("cancelled"):
            return 3
        if summary.get("budget_halted") or summary.get("completed_slots") != summary.get("total_slots"):
            return 2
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
