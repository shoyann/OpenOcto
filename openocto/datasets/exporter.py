"""Closed-loop data flywheel: export verified OpenOcto runs into SFT, DPO, and LeRobot datasets.

Only runs passing cryptographic manifest integrity and outcome consistency gates
are exported by default, sealing physics provenance on every training example.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from openocto.analytics.taxonomy import classify_failure, extract_grounding_timeline
from openocto.reporting.outcomes import validate_outcome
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


def _extract_turns(run_dir: Path, record: dict[str, Any]) -> list[dict[str, Any]]:
    timeline = extract_grounding_timeline(run_dir)
    turns: list[dict[str, Any]] = []
    for item in timeline:
        if item["type"] != "tool_call":
            continue
        frame_rel = item.get("frame_path")
        frame_abs = str((run_dir / frame_rel).resolve()) if frame_rel else None
        turns.append(
            {
                "turn": item["turn"],
                "frame_path": frame_abs,
                "frame_sim_seconds": item.get("frame_sim_seconds", 0.0),
                "operation": item.get("operation"),
                "arguments": item.get("arguments"),
                "planned_control_steps": item.get("planned_control_steps"),
            }
        )
    return turns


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
    exported_runs = 0
    with dest.open("w", encoding="utf-8") as fh:
        for rdir, record in runs:
            if record.get("success") is not True:
                continue
            if record.get("mode") == "engineering" and not include_engineering:
                continue
            turns = _extract_turns(rdir, record)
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
    }


def export_dpo_dataset(
    root_dir: str | Path,
    output_path: str | Path,
    *,
    verified_only: bool = True,
) -> dict[str, Any]:
    """Pair verified success vs failure trajectories on the exact same (scenario, seed, physics_fingerprint)."""
    runs = _discover_verified_runs(root_dir, verified_only=verified_only)
    buckets: dict[tuple[str, int, str], dict[str, list[tuple[Path, dict[str, Any]]]]] = defaultdict(
        lambda: {"pass": [], "fail": []}
    )
    for rdir, record in runs:
        if not isinstance(record.get("success"), bool):
            continue
        fp = str((record.get("physics_fingerprint") or {}).get("sha256") or "legacy")
        key = (str(record.get("scenario_id") or "lab001"), int(record.get("seed") or 0), fp)
        buckets[key]["pass" if record["success"] else "fail"].append((rdir, record))

    dest = Path(output_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    pairs = 0
    with dest.open("w", encoding="utf-8") as fh:
        for (scenario_id, seed, fp), group in sorted(buckets.items()):
            if not group["pass"] or not group["fail"]:
                continue
            for pass_dir, pass_rec in group["pass"]:
                chosen_turns = _extract_turns(pass_dir, pass_rec)
                for fail_dir, fail_rec in group["fail"]:
                    rejected_turns = _extract_turns(fail_dir, fail_rec)
                    if not chosen_turns or not rejected_turns:
                        continue
                    attribution = classify_failure(fail_rec)
                    row = {
                        "schema": "openocto-dpo-v1",
                        "scenario_id": scenario_id,
                        "seed": seed,
                        "physics_fingerprint_sha256": fp,
                        "prompt": pass_rec.get("task_instruction") or pass_rec.get("instruction"),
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
        "matched_buckets": sum(1 for g in buckets.values() if g["pass"] and g["fail"]),
    }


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
    data_dir = out / "data" / "chunk-000"
    meta_dir = out / "meta"
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    task_to_index: dict[str, int] = {}
    episodes_meta: list[dict[str, Any]] = []
    total_frames = 0
    global_index = 0
    fps = 200

    for rdir, record in runs:
        if success_only and record.get("success") is not True:
            continue
        events_path = rdir / "events.jsonl"
        if not events_path.is_file():
            continue

        instruction = str(record.get("task_instruction") or record.get("instruction") or record.get("scenario_id") or "")
        if instruction not in task_to_index:
            task_to_index[instruction] = len(task_to_index)
        task_index = task_to_index[instruction]

        latest_state = [0.0] * 11  # 7 joint_pos + 3 eef_pos + 1 gripper
        step_rows: list[dict[str, Any]] = []
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            kind = ev.get("kind")
            payload = ev.get("payload") or {}
            if kind == "observation":
                robot = payload.get("robot") or {}
                jp = list(robot.get("joint_pos") or [0.0] * 7)[:7]
                eef = list(robot.get("eef_pos") or [0.0] * 3)[:3]
                grip = list(robot.get("gripper") or [0.0])[:1]
                if len(jp) == 7 and len(eef) == 3 and len(grip) == 1:
                    latest_state = [float(x) for x in (*jp, *eef, *grip)]
            elif kind == "control_step":
                act = [float(x) for x in (payload.get("action") or [0.0, 0.0, 0.0, 0.0])]
                step_rows.append(
                    {
                        "action": act,
                        "observation.state": list(latest_state),
                        "timestamp": float(payload.get("simulated_seconds") or 0.0),
                        "operation": str(payload.get("operation") or ""),
                    }
                )
        if not step_rows:
            continue

        ep_idx = len(episodes_meta)
        dt = float(record.get("physics_timestep_seconds") or record.get("physics_dt") or 0.005)
        fps = max(1, round(1.0 / dt))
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
        pq.write_table(table, data_dir / f"episode_{ep_idx:06d}.parquet")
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
        "total_frames": total_frames,
        "total_tasks": len(task_to_index),
    }
