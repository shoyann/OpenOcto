#!/usr/bin/env python3
"""Publish a labelled partial V0.3 evidence export; never run trials or call APIs."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image

from openocto.reporting import aggregate_external_runs, verify_run

NOTICE = (
    "Partial artifact export: config.json, result.json, manifest.json and frames.json are byte-identical "
    "copies. Raw events, most images, reports and recordings remain in the complete local sources. "
    "The original manifest was validated against those complete sources before export. "
    "Running verify_run on this partial directory cannot reproduce full-source validation."
)
GROUPS = (
    ("development", "runs/v0.3-development/lab003-design1", 6),
    ("workbench-ui", "runs/v03-workbench-ui-20261028", 2),
    ("clean-install", "evidence/v03-clean-install-online/workspace/runs", 11),
)
COPIES = ("config.json", "result.json", "manifest.json", "frames.json")
PUBLIC = {
    "tool_call": {"policy", "operation", "target", "reason", "arguments", "external_decisions",
                  "external_waiting_seconds", "planned_control_steps", "source"},
    "tool_result": {"operation", "feedback", "control_steps", "robot"},
}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    prose(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def rel(path, root):
    return path.resolve().relative_to(root.resolve()).as_posix()


def describe(path, root):
    return {"source_path": rel(path, root), "sha256": sha(path), "bytes": path.stat().st_size}


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = sha(source)
    if target.exists() and sha(target) != digest:
        raise RuntimeError(f"Refusing to overwrite different published evidence: {target}")
    if not target.exists():
        shutil.copyfile(source, target)
    if sha(target) != digest:
        raise RuntimeError(f"Copy verification failed: {target}")
    return {"sha256": digest, "bytes": source.stat().st_size, "byte_identical": True}


def inventory(root):
    runs = []
    for family, location, count in GROUPS:
        paths = sorted(p.parent for p in (root / location).glob("*/result.json"))
        if len(paths) != count:
            raise RuntimeError(f"Expected {count} finalized {family} runs; found {len(paths)}")
        for path in paths:
            if not (path / "manifest.json").is_file():
                raise RuntimeError(f"Run not finalized: {path}")
            value = read(path / "result.json")
            group = family
            if family == "clean-install":
                group = "independent-astra" if value["mode"] == "assistant" else "clean-install-engineering"
            runs.append((group, path, value))
    external = [value for group, _, value in runs if group == "independent-astra"]
    if sorted(v["seed"] for v in external) != [3000, 3001, 3002, 3003]:
        raise RuntimeError("Require the complete finalized four-seed external set")
    if any(v.get("external_operator_model") != "gpt-6-astra" for v in external):
        raise RuntimeError("Unexpected external operator label")
    return runs


def timeline(source, target, root):
    selected = []
    for line in (source / "events.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["kind"] not in PUBLIC:
            continue
        selected.append({
            "original_sequence": event["sequence"], "original_event_sha256": event["sha256"],
            "original_previous_hash": event["previous_hash"], "timestamp_utc": event["timestamp_utc"],
            "wall_seconds": event["wall_seconds"], "kind": event["kind"],
            "public_payload": {k: v for k, v in event["payload"].items() if k in PUBLIC[event["kind"]]},
        })
    value = {
        "schema": "openocto-selected-public-actions-v1",
        "derivation": "Selected tool_call/tool_result events and public fields; not a complete hash chain",
        "original_events": describe(source / "events.jsonl", root),
        "omitted": ["control steps", "images", "privileged scores", "grounded world coordinates",
                    "full transcript", "nonpublic metadata"],
        "events": selected,
    }
    write(target, value)
    return {"path": target.name, "sha256": sha(target), "selected_events": len(selected),
            "original_events_sha256": value["original_events"]["sha256"]}


def export_run(group, source, record, root, output, rerun):
    verification = verify_run(source)
    if not verification.get("valid"):
        raise RuntimeError(f"Invalid raw source: {source}")
    native = subprocess.run([str(rerun), "rrd", "verify", str(source / "replay.rrd")],
                            text=True, capture_output=True, check=False)
    if native.returncode:
        raise RuntimeError(f"Native RRD validation failed: {source}: {native.stderr}")
    target = output / "runs" / group / source.name
    copied = {name: copy(source / name, target / name) for name in COPIES}
    actions = timeline(source, target / "public-actions.json", root)
    prose(target / "README.md",
        f"# {source.name}\n\n{NOTICE}\n\n"
        f"Family: {group}. Original source: `{rel(source, root)}`.\n\n"
        "public-actions.json is a selected derived view with original event hashes and source-file SHA-256. "
        "Omitted events mean it cannot independently validate the complete original event chain.\n",
        encoding="utf-8",
    )
    fields = ("scenario_id", "seed", "mode", "status", "success", "control_steps", "simulated_seconds",
              "model", "external_operator_model", "external_decisions", "external_waiting_seconds",
              "model_calls", "http_requests")
    return {
        "run_id": source.name, "group": group, "source_directory": rel(source, root),
        "export_directory": rel(target, output), "partial_artifact_export": True,
        **{key: record.get(key) for key in fields},
        "label": read(source / "config.json").get("label", ""), "official_api_benchmark": False,
        "source_sha256": record.get("provenance", {}).get("source_sha256"),
        "asset_sha256": record.get("provenance", {}).get("asset_sha256"),
        "physics_fingerprint_sha256": record.get("physics_fingerprint", {}).get("sha256"),
        "copied_files": copied, "selected_public_actions": actions, "raw_source_verification": verification,
        "native_rrd_verification": {
            "command": [rel(rerun, root), "rrd", "verify", rel(source / "replay.rrd", root)],
            "exit_code": native.returncode, "stdout": native.stdout, "stderr": native.stderr,
            "source": describe(source / "replay.rrd", root),
            "scope": "Native binary format validation; visual native playback remains unverified",
        },
        "raw_source_video": describe(source / "video.mp4", root),
    }


def make_gif(source, target, root):
    if target.exists():
        raise RuntimeError(f"Refusing to overwrite existing media: {target}")
    manifest = read(source / "manifest.json")
    # Latest observation wins at identical simulation timestamps. Operator wait
    # adds wall time, never fabricated simulation frames.
    unique = {float(f["simulated_seconds"]): f["path"] for f in read(source / "frames.json")}
    ordered = sorted(unique.items())
    images, durations, selected = [], [], []
    for index, (stamp, filename) in enumerate(ordered):
        end = ordered[index + 1][0] if index + 1 < len(ordered) else stamp + .1
        ticks = round(end * 50) - round(stamp * 50)
        if ticks <= 0:
            continue
        with Image.open(source / filename) as picture:
            picture = picture.convert("RGB")
            picture.thumbnail((480, 360), Image.Resampling.LANCZOS)
            # A shared palette keeps unchanged pixels identical between frames,
            # permitting GIF delta compression without changing image content.
            if images:
                images.append(picture.quantize(palette=images[0], dither=Image.Dither.NONE))
            else:
                images.append(picture.quantize(colors=256, method=Image.Quantize.MAXCOVERAGE,
                                               dither=Image.Dither.NONE))
        durations.append(ticks * 10)
        selected.append({"source_frame": filename, "simulation_seconds": stamp,
                         "playback_duration_ms": ticks * 10, "source_frame_sha256": manifest["files"][filename]})
    images[0].save(target, save_all=True, append_images=images[1:], duration=durations,
                   loop=0, optimize=True, disposal=1)
    with Image.open(target) as gif:
        actual_ms = 0
        for i in range(gif.n_frames):
            gif.seek(i)
            actual_ms += gif.info.get("duration", 0)
        size, count = gif.size, gif.n_frames
    if actual_ms != sum(durations):
        raise RuntimeError("Encoded GIF timing disagrees with selected frame durations")
    return {
        "file": target.name, "sha256": sha(target), "bytes": target.stat().st_size,
        "kind": "derived GIF from actual observed PNG frames", "source_run": rel(source, root),
        "source_frames_index": describe(source / "frames.json", root),
        "speed": "2x simulation time with centisecond rounding, plus 50 ms final-frame hold",
        "external_waiting": "Excluded: simulation does not advance while awaiting operator decisions",
        "image_transform": "Aspect-preserving resize to at most 480x360 and shared 256-color maximum-coverage palette; no generated frames",
        "dimensions": list(size), "encoded_frames": count, "playback_duration_seconds": actual_ms / 1000,
        "recorded_final_simulation_seconds": ordered[-1][0], "selected_frames": selected,
    }


def export_media(runs, root, media):
    selected = {}
    for group, path, record in runs:
        if group == "clean-install-engineering" and record["scenario_id"] == "lab003" and record["seed"] == 3000:
            selected["lab003-engineering-3000"] = path
        if group == "independent-astra" and record["seed"] == 3000:
            selected["lab003-astra-3000"] = path
    if len(selected) != 2:
        raise RuntimeError("Missing required media sources")
    files = []
    for label, path in selected.items():
        target = media / f"{label}.mp4"
        files.append({
            "file": target.name, **copy(path / "video.mp4", target), "kind": "byte-identical recorded MP4",
            "source": describe(path / "video.mp4", root),
            "timing": "Original recorder resamples observed images onto a 20 FPS simulation timeline; operator waiting is excluded",
            "note": "Most recent observed images are held between captures; no interpolated image content or measured inference latency",
        })
        files.append(make_gif(path, media / f"{label}-2x.gif", root))
    path = selected["lab003-astra-3000"]
    if (path / "replay.rrd").stat().st_size >= 100_000_000:
        raise RuntimeError("Selected RRD exceeds the public artifact size limit")
    target = media / "lab003-astra-3000.rrd"
    files.append({
        "file": target.name, **copy(path / "replay.rrd", target), "kind": "byte-identical native RRD",
        "source": describe(path / "replay.rrd", root),
        "native_validation": "rerun rrd verify passed against the complete source",
        "visual_native_playback": "Unverified; launching a viewer is not a visual playback check",
    })
    value = {
        "schema": "openocto-v03-media-provenance-v1", "generated_frames": False,
        "operator_identity": "Recorded external launch label; see ../../results/v0.3/operator-provenance.json",
        "files": files,
    }
    write(media / "provenance.json", value)
    prose(media / "README.md",
          "# V0.3 recorded media\n\n"
          "Actual clean-install LAB-003 observations. MP4 and RRD files are byte-identical copies from verified "
          "raw experiments. GIFs use observed PNG frames at 2x simulation speed, with a 50 ms final-frame hold, "
          "centisecond timing rounding, resizing and palette quantization. Operator waiting is excluded. "
          "No frames or successful actions were generated.\n\n"
          "| Trial | Video | 2x preview | Complete original source directory |\n| --- | --- | --- | --- |\n"
          + "\n".join(f"| {label} | [MP4]({label}.mp4) | [GIF]({label}-2x.gif) | `{rel(path, root)}` |"
                      for label, path in selected.items())
          + "\n\n[Astra seed 3000 native RRD](lab003-astra-3000.rrd) passed native binary verification. "
          "A native viewer was launched separately, but visual native playback remains unverified.\n\n"
          "[provenance.json](provenance.json) records source/output SHA-256 values, exact source frames and timing. "
          "The [evidence index](../../results/v0.3/README.md) separates all trial families and explains partial exports.\n")
    return value


def export_clean_install(root, output):
    source = root / "evidence/v03-clean-install-online"
    acceptance = read(source / "acceptance.json")
    if acceptance.get("passed") is not True or len(acceptance.get("trials", [])) != 7:
        raise RuntimeError("Clean installation acceptance is incomplete")
    target = output / "clean-install-logs"
    commands = []
    for original in acceptance["commands"]:
        command = deepcopy(original)
        command["logs"] = {}
        for stream in ("stdout", "stderr"):
            filename = f"{command['name']}.{stream}.txt"
            command["logs"][stream] = {
                "path": f"clean-install-logs/{filename}", **copy(source / filename, target / filename),
                "source_path": rel(source / filename, root),
            }
        commands.append(command)
    isolation = next(row for row in commands if row["name"] == "assert-isolation")
    proof = (source / "assert-isolation.stdout.txt").read_text().splitlines()
    if isolation["exit_code"] != 0 or "-I" not in isolation["argv"] or len(proof) != 2:
        raise RuntimeError("Successful Python -I isolated import proof missing")
    if not proof[1].startswith(str(source / "venv") + "/") or "/site-packages/openocto/" not in proof[1]:
        raise RuntimeError("Import resolved outside clean installed site-packages")
    value = {
        "schema": "openocto-v03-clean-install-public-summary-v1",
        "derivation": "Recorded acceptance summary with byte-identical command logs; trial records exported separately",
        "source": describe(source / "acceptance.json", root), "passed": acceptance["passed"],
        "paid_model_api_calls": acceptance["paid_model_api_calls"], "engineering_trial_count": 7,
        "distributions": acceptance["distributions"],
        "import_isolation": {"python_isolated_flag": "-I", "runtime_prefix_assertion_passed": True,
                             "version": proof[0], "import_path": proof[1], "command": isolation["argv"],
                             "stdout": "clean-install-logs/assert-isolation.stdout.txt"},
        "commands": commands, "browser_walkthrough": "Separate evidence; CLI acceptance is not browser acceptance",
        "later_ui_patch": "Frontend/state patch validated separately; original wheel hashes and records are preserved",
    }
    write(output / "clean-install.json", value)
    copy(source / "doctor.json", target / "doctor.json")
    copy(source / "requirements.txt", target / "requirements.txt")
    return value


def prose(path, value, *, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding=encoding) != value:
            raise RuntimeError(f"Refusing to overwrite existing export: {path}")
        return
    with path.open("x", encoding=encoding) as stream:
        stream.write(value)


def export_external(runs, root, output):
    sources = [path for group, path, _ in runs if group == "independent-astra"]
    local = root / "evidence/v03-public-export-derived/external-aggregate"
    protocol = read(sources[0] / "result.json")["benchmark_protocol"]
    value = aggregate_external_runs(sources, local, protocol=protocol)
    if not value["complete_external_batch"] or not value["complete_fixed_seed_set"] or value["validation_issues"]:
        raise RuntimeError(f"External complete-protocol gate failed: {value['validation_issues']}")
    public, replacements = deepcopy(value), []
    for trial in public["trials"]:
        target = f"runs/independent-astra/{trial['run_id']}"
        for field, replacement in (("artifact_path", target), ("report", f"{target}/README.md")):
            replacements.append({"run_id": trial["run_id"], "field": field,
                                 "original": trial[field], "public": replacement})
            trial[field] = replacement
    public["public_export"] = {
        "partial_artifacts": True, "notice": NOTICE,
        "original_summary": describe(local / "external-aggregate.json", root),
        "transformation": "Only per-trial artifact_path and report locations changed; original HTML reports not exported",
        "path_replacements": replacements,
        "scope": "Four external Astra trials only; development, UI and engineering excluded",
    }
    write(output / "external-assistant-summary.json", public)
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    output, media = root / "docs/results/v0.3", root / "docs/media/v0.3"
    runs = inventory(root)
    rerun = Path(sys.executable).with_name("rerun")
    if not rerun.is_file() or not rerun.resolve().is_relative_to(root):
        raise RuntimeError("Use the repository environment and its pinned Rerun binary")
    # Existing root-owned operator/browser/validation evidence is never changed.
    output.mkdir(parents=True, exist_ok=True)
    media.mkdir(parents=True, exist_ok=True)
    entries = []
    for group, source, record in runs:
        entries.append(export_run(group, source, record, root, output, rerun))
        print(json.dumps({"verified": source.name, "group": group, "status": record["status"]}), flush=True)
    clean = export_clean_install(root, output)
    external = export_external(runs, root, output)
    media_value = export_media(runs, root, media)
    groups = {
        "development": {"count": 6, "scope": "Four reference successes, two deliberate wrong-target failures; no aggregate rate"},
        "workbench-ui": {"count": 2, "scope": "Cancellation and success; UI workflow evidence only"},
        "clean-install-engineering": {"count": 7, "scope": "Installed-wheel physical diagnostics across three built-ins and one plugin"},
        "independent-astra": {"count": 4, "scope": "Complete external-assistant protocol; separate from official API benchmarks"},
    }
    index = {
        "schema": "openocto-v03-partial-evidence-index-v1", "exported_utc": datetime.now(timezone.utc).isoformat(),
        "notice": NOTICE, "export_script": describe(Path(__file__), root),
        "grouping": groups, "cross_family_pooling": False, "raw_run_count": len(entries),
        "all_raw_manifests_verified": True, "all_native_rrd_files_verified": True,
        "paid_model_api_calls": 0, "official_api_benchmark_claim": False,
        "operator_provenance": "operator-provenance.json",
        "independent_external_summary": "external-assistant-summary.json",
        "clean_install_summary": "clean-install.json", "media_provenance": "../../media/v0.3/provenance.json",
        "native_visual_playback": "Unverified; binary verification and viewer launch are separate",
        "runs": entries,
    }
    write(output / "index.json", index)
    rows = [
        f"| {e['group']} | {e['scenario_id']} | {e['seed']} | {e['status']} | {e['control_steps']:,} | "
        f"[{e['run_id']}]({e['export_directory']}/README.md) |" for e in entries
    ]
    prose(output / "README.md",
          "# V0.3 evidence index\n\n" + NOTICE + "\n\n"
          "All 19 complete local manifests and 19 native RRD files were verified before export. "
          "Cancellation and deliberate failures are retained. The four families are not pooled.\n\n"
          "- [Source hashes, verification and per-run index](index.json)\n"
          "- [Clean-install commands, wheel hashes and Python -I import proof](clean-install.json)\n"
          "- [Four-seed external Astra summary](external-assistant-summary.json)\n"
          "- [Operator launch and context provenance](operator-provenance.json)\n"
          "- [Actual video, 2x GIF and native RRD media](../../media/v0.3/README.md)\n\n"
          f"The clean-wheel engineering acceptance passed {clean['engineering_trial_count']} runs. "
          f"The external Astra protocol contains {external['recorded_trials']} scored trials and "
          f"{external['successes']} successes. Complete seed, identity, physics and zero-API-call gates passed. "
          "This is an external Codex-session experiment, not an official paid-API benchmark. Model identity "
          "and context isolation rely on the separately recorded launch provenance, not API response attestation.\n\n"
          "The later frontend/state patch and browser walkthrough are separately documented by the release owner. "
          "Original acceptance wheel hashes and run records remain unchanged. Native binary verification passed; "
          "visual native playback remains unverified.\n\n"
          "| Family | Scenario | Seed | Outcome | Steps | Partial artifact export |\n"
          "| --- | --- | --- | --- | --- | --- |\n" + "\n".join(rows) + "\n\n"
          "Export command: `.venv/bin/python scripts/export_v03_evidence.py`. The exporter reads complete retained "
          "sources and refuses to overwrite differing public artifacts. public-actions.json selects public "
          "tool events with original event hashes and source events-file SHA-256; it cannot independently "
          "validate the omitted event chain.\n")
    print(json.dumps({"exported_runs": len(entries), "media_files": len(media_value["files"]),
                      "index": rel(output / "README.md", root),
                      "external_complete": external["complete_external_batch"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
