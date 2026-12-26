"""Closed-loop data flywheel: export verified OpenOcto runs into SFT, DPO, and LeRobot datasets.

Only runs passing cryptographic manifest integrity and outcome consistency gates
are exported by default, sealing physics provenance on every training example.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
from typing import Any

from openocto.analytics.taxonomy import classify_failure, extract_grounding_timeline
from openocto.perception import VisualTarget
from openocto.reporting.outcomes import validate_outcome
from openocto.reporting.protocol import physics_compatibility
from openocto.reporting.recorder import verify_run


def _discover_verified_runs(root_dir: str | Path, *, verified_only: bool = True) -> list[tuple[Path, dict[str, Any]]]:
    root = Path(root_dir).resolve()
    if not root.exists():
        return []
    found: list[tuple[Path, dict[str, Any]]] = []
    for res_path in sorted(root.rglob("result.json")):
        rdir = res_path.parent
        if any(part.startswith(".") for part in rdir.relative_to(root).parts):
            continue
        try:
            record = json.loads(res_path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                continue
            if verified_only:
                verify_run(rdir)
                outcome = validate_outcome(record)
                if not outcome["valid"]:
                    continue
            found.append((rdir, record))
        except Exception:
            continue
    return found


def _extract_turns(run_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Keep only replayable visual actions. Never infer targets from privileged states."""
    turns = []
    skipped = 0
    for item in extract_grounding_timeline(run_dir):
        if item["type"] != "tool_call":
            continue
        operation = item.get("operation")
        arguments = item.get("arguments")
        frame = (run_dir / item["frame_path"]).resolve() if item.get("frame_path") else None
        if (not isinstance(operation, str) or not operation or not isinstance(arguments, dict)
                or not frame or not frame.is_relative_to(run_dir) or not frame.is_file()):
            skipped += 1
            continue
        required = {"pick": ("target",), "place": ("target",), "push": ("start_target", "end_target")}
        try:
            for field in required.get(operation, ()):
                VisualTarget.model_validate(arguments.get(field))
        except ValueError:
            skipped += 1
            continue
        # The tool schema requires an explanation string. An empty string
        # carries no invented rationale for early engineering target logs.
        arguments.setdefault("explanation", "")
        if not isinstance(arguments["explanation"], str) or len(arguments["explanation"]) > 500:
            skipped += 1
            continue
        turns.append({
            "turn": item["turn"],
            "frame_path": str(frame),
            "frame_sim_seconds": item.get("frame_sim_seconds", 0.0),
            "operation": operation,
            "arguments": arguments,
            "planned_control_steps": item.get("planned_control_steps"),
        })
    return turns, skipped


def export_sft_dataset(
    root_dir: str | Path,
    output_path: str | Path,
    *,
    verified_only: bool = True,
    include_engineering: bool = True,
) -> dict[str, Any]:
    """Export verified successful runs as multimodal tool-calling SFT JSONL."""
    runs = _discover_verified_runs(root_dir, verified_only=verified_only)
    dest = Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    examples = 0
    exported_runs = skipped_turns = 0
    with dest.open("w", encoding="utf-8") as fh:
        for rdir, record in runs:
            if record.get("success") is not True:
                continue
            if record.get("mode") == "engineering" and not include_engineering:
                continue
            turns, missing = _extract_turns(rdir)
            skipped_turns += missing
            if not turns:
                continue
            exported_runs += 1
            for turn in turns:
                row = {
                    "schema": "openocto-sft-v1",
                    "run_id": record.get("run_id") or rdir.name,
                    "scenario_id": record.get("scenario_id") or "lab001",
                    "seed": record.get("seed"),
                    "mode": record.get("mode"),
                    "model": record.get("model"),
                    "physics_fingerprint_sha256": (record.get("physics_fingerprint") or {}).get("sha256"),
                    "instruction": record.get("task_instruction") or record.get("instruction"),
                    "turn": turn["turn"],
                    "image_path": turn["frame_path"],
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": str(record.get("task_instruction") or record.get("instruction") or "")}, {"type": "image_path", "path": turn["frame_path"]}]},
                        {"role": "assistant", "tool_call": {"name": turn["operation"], "arguments": turn["arguments"]}},
                    ],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                examples += 1
    return {
        "format": "sft-jsonl",
        "output_path": str(dest),
        "exported_runs": exported_runs,
        "exported_examples": examples,
        "skipped_turns": skipped_turns,
    }


def export_dpo_dataset(
    root_dir: str | Path,
    output_path: str | Path,
    *,
    verified_only: bool = True,
) -> dict[str, Any]:
    """Pair verified success vs failure trajectories on the exact same (scenario, seed, physics_fingerprint)."""
    runs = _discover_verified_runs(root_dir, verified_only=verified_only)
    buckets = defaultdict(lambda: {"pass": [], "fail": []})
    skipped_turns = skipped_runs = 0
    for rdir, record in runs:
        if not isinstance(record.get("success"), bool):
            continue
        physics = physics_compatibility([record])
        if physics["physics_validation_issues"]:
            skipped_runs += 1
            continue
        fp = physics["physics_fingerprint_sha256"]
        provenance = record.get("provenance") or {}
        identity = fp or (provenance["source_sha256"], provenance["asset_sha256"])
        prompt = record.get("task_instruction") or record.get("instruction")
        key = (record.get("scenario_id") or "lab001", record.get("seed"), identity, prompt)
        turns, missing = _extract_turns(rdir)
        skipped_turns += missing
        if not turns or missing:
            # A partial trajectory would attribute the verdict to different actions.
            skipped_runs += 1
            continue
        buckets[key]["pass" if record["success"] else "fail"].append((rdir, record, turns))

    dest = Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    pairs = 0
    with dest.open("w", encoding="utf-8") as fh:
        for (scenario_id, seed, identity, prompt), group in buckets.items():
            if not group["pass"] or not group["fail"]:
                continue
            for pass_dir, pass_rec, chosen_turns in group["pass"]:
                for fail_dir, fail_rec, rejected_turns in group["fail"]:
                    attribution = classify_failure(fail_rec)
                    row = {
                        "schema": "openocto-dpo-v1",
                        "scenario_id": scenario_id,
                        "seed": seed,
                        "physics_fingerprint_sha256": identity if isinstance(identity, str) else None,
                        "prompt": prompt,
                        "chosen": {
                            "run_id": pass_rec.get("run_id") or pass_dir.name,
                            "model": pass_rec.get("model"),
                            "control_steps": pass_rec.get("control_steps"),
                            "turns": chosen_turns,
                        },
                        "rejected": {
                            "run_id": fail_rec.get("run_id") or fail_dir.name,
                            "model": fail_rec.get("model"),
                            "status": fail_rec.get("status"),
                            "failure_category": attribution.primary_category,
                            "failure_tags": list(attribution.tags),
                            "control_steps": fail_rec.get("control_steps"),
                            "turns": rejected_turns,
                        },
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    pairs += 1
    return {
        "format": "dpo-jsonl",
        "output_path": str(dest),
        "exported_pairs": pairs,
        "skipped_runs": skipped_runs,
        "skipped_turns": skipped_turns,
        "matched_buckets": sum(1 for g in buckets.values() if g["pass"] and g["fail"]),
    }


def _step_vectors(payload, index, dt):
    """Accept an exact pre-action robot observation, never a held video sample."""
    robot = payload.get("robot_before")
    if not isinstance(robot, dict):
        raise ValueError("missing_robot_before")
    fields = (robot.get("joint_pos"), robot.get("eef_pos"), robot.get("gripper"), payload.get("action"))
    for vector, size in zip(fields, (7, 3, 1, 4), strict=True):
        if (not isinstance(vector, list) or len(vector) != size
                or not all(type(v) in (int, float) and math.isfinite(v) for v in vector)):
            raise ValueError("invalid_vectors")
    time_before = payload.get("state_time_before")
    if (type(payload.get("step")) is not int or payload["step"] != index + 1 or type(time_before) not in (int, float)
            or not math.isclose(time_before, index * dt, abs_tol=1e-6)):
        raise ValueError("misaligned_control_step")
    joints, eef, grip, action = fields
    return {"action": action, "observation.state": joints + eef + grip, "timestamp": time_before}


def export_lerobot_dataset(
    root_dir: str | Path,
    output_dir: str | Path,
    *,
    verified_only: bool = True,
    success_only: bool = True,
) -> dict[str, Any]:
    """Export verified control-step trajectories as LeRobot v2.1-compatible Parquet dataset."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    runs = _discover_verified_runs(root_dir, verified_only=verified_only)
    out = Path(output_dir).resolve()
    meta_dir = out / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    task_to_index: dict[str, int] = {}
    episodes_meta: list[dict[str, Any]] = []
    total_frames = 0
    global_index = 0
    fps = None
    skipped_episodes = []

    for rdir, record in runs:
        if success_only and record.get("success") is not True:
            continue
        events_path = rdir / "events.jsonl"
        if not events_path.is_file():
            continue

        dt = record.get("physics_timestep_seconds", record.get("physics_dt"))
        step_rows = []
        try:
            if type(dt) not in (int, float) or not math.isfinite(dt) or dt <= 0:
                raise ValueError("invalid_timestep")
            with events_path.open(encoding="utf-8") as stream:
                for line in stream:
                    event = json.loads(line)
                    if event.get("kind") == "control_step":
                        step_rows.append(_step_vectors(event["payload"], len(step_rows), dt))
            if not step_rows or record.get("control_steps") != len(step_rows):
                raise ValueError("incomplete_control_steps")
            if fps is not None and not math.isclose(dt, 1.0 / fps, abs_tol=1e-9):
                raise ValueError("incompatible_timestep")
        except (ValueError, TypeError, KeyError) as exc:
            skipped_episodes.append({"run_id": record.get("run_id") or rdir.name, "reason": str(exc)})
            continue

        instruction = str(record.get("task_instruction") or record.get("instruction") or record.get("scenario_id") or "")
        task_index = task_to_index.setdefault(instruction, len(task_to_index))
        ep_idx = len(episodes_meta)
        fps = round(1.0 / dt) if (1.0 / dt).is_integer() else 1.0 / dt
        n = len(step_rows)
        table = pa.table(
            {
                "episode_index": pa.array([ep_idx] * n, type=pa.int64()),
                "frame_index": pa.array(list(range(n)), type=pa.int64()),
                "index": pa.array(list(range(global_index, global_index + n)), type=pa.int64()),
                "timestamp": pa.array([r["timestamp"] for r in step_rows], type=pa.float32()),
                "action": pa.array([r["action"] for r in step_rows], type=pa.list_(pa.float32())),
                "observation.state": pa.array([r["observation.state"] for r in step_rows], type=pa.list_(pa.float32())),
                "task_index": pa.array([task_index] * n, type=pa.int64()),
                "next.done": pa.array([i == n - 1 for i in range(n)], type=pa.bool_()),
                "next.success": pa.array([bool(record.get("success")) and i == n - 1 for i in range(n)], type=pa.bool_()),
            }
        )
        chunk_dir = out / "data" / f"chunk-{ep_idx // 1000:03d}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, chunk_dir / f"episode_{ep_idx:06d}.parquet")
        global_index += n
        total_frames += n
        episodes_meta.append(
            {
                "episode_index": ep_idx,
                "tasks": [instruction],
                "length": n,
                "run_id": record.get("run_id") or rdir.name,
                "scenario_id": record.get("scenario_id") or "lab001",
                "seed": record.get("seed"),
                "success": record.get("success"),
                "physics_fingerprint_sha256": (record.get("physics_fingerprint") or {}).get("sha256"),
            }
        )

    (meta_dir / "episodes.jsonl").write_text(
        "".join(json.dumps(ep, ensure_ascii=False) + "\n" for ep in episodes_meta),
        encoding="utf-8",
    )
    (meta_dir / "tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": idx, "task": task}, ensure_ascii=False) + "\n" for task, idx in task_to_index.items()),
        encoding="utf-8",
    )
    info = {
        "codebase_version": "v2.1",
        "source": "openocto-verified-export-v1",
        "robot_type": "franka_panda",
        "fps": fps,
        "total_episodes": len(episodes_meta),
        "skipped_episodes": skipped_episodes,
        "total_frames": total_frames,
        "total_tasks": len(task_to_index),
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "features": {
            "action": {"dtype": "float32", "shape": [4], "names": ["x", "y", "z", "gripper_open"]},
            "observation.state": {"dtype": "float32", "shape": [11], "names": ["j0", "j1", "j2", "j3", "j4", "j5", "j6", "eef_x", "eef_y", "eef_z", "gripper"]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "format": "lerobot-v2.1",
        "output_dir": str(out),
        "total_episodes": len(episodes_meta),
        "skipped_episodes": skipped_episodes,
        "total_frames": total_frames,
        "total_tasks": len(task_to_index),
    }
