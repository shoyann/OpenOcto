"""Synthetic records exercising ranking, proof and dataset boundaries. No model or simulator."""
import hashlib
import json
from types import SimpleNamespace
import zipfile

import numpy as np
import pyarrow.parquet as pq
import pytest

from _physics_fixtures import fingerprint_fields, fingerprint_fixture
from openocto.analytics import (
    build_leaderboard, export_evidence_bundle, export_leaderboard,
    pairwise_significance, verify_evidence_bundle,
)
from openocto.config import Settings
from openocto.datasets import export_dpo_dataset, export_lerobot_dataset, export_sft_dataset
from openocto.evaluation.runner import ArtifactSink
from openocto.physics_fingerprint import make_physics_fingerprint
from openocto.reporting.recorder import RunRecorder, verify_run
from openocto.scenarios import get_scenario
from openocto.worlds.perturbations import sample_perturbation


def _trial(root, *, seed=4000, model="fixture", status="success", unchanged=True,
           profile="nominal", friction=1.0, family="a" * 64, log=None, mode="benchmark", source=None):
    spec = get_scenario("lab004")
    settings = Settings(scenario_id=spec.id, seed=seed, mode=mode, model=model, perturbation_profile=profile)
    config = fingerprint_fixture(spec.id, spec.revision, spec.scoring_version)["configuration"]
    config["world"]["friction"] = friction
    if profile != "nominal":
        config["world"].update(perturbation=sample_perturbation(profile, seed), perturbation_family_sha256=family)
    fp = make_physics_fingerprint(config)
    rec = RunRecorder(root, {
        **settings.public_dict(), "scenario_revision": spec.revision, "scoring_version": spec.scoring_version,
        "benchmark_protocol": spec.protocol(settings), "physics_fingerprint": fp,
    })
    success = {"success": True, "task_failure": False}.get(status)
    rec.finish({
        **fingerprint_fields(fp), "physics_configuration_unchanged": unchanged,
        "status": status, "success": success, "task_instruction": spec.instruction, "decision_source": source,
        "privileged_evaluation": {"success": success, "scoring_version": spec.scoring_version},
        "control_steps": log(rec) if log else 1, "physics_timestep_seconds": settings.physics_dt,
    })
    return rec.path


@pytest.mark.parametrize("seed", [4000, 4001])
def test_leaderboard_rejects_physics_conflicts_even_across_models(tmp_path, seed):
    _trial(tmp_path)
    _trial(tmp_path, model="other", seed=seed, friction=0.8)
    board = build_leaderboard(tmp_path)
    assert board["entries"] == board["pairwise_significance"] == []
    assert board["rejected_run_count"] == 2
    assert "lab004@nominal" in board["physics_warnings"][0]


def test_leaderboard_rejects_drift_and_requires_a_verified_perturbation_family(tmp_path):
    _trial(tmp_path, unchanged=False)
    for seed in [4000, 4001]:
        _trial(tmp_path, seed=seed, profile="physics_drift")
    board = build_leaderboard(tmp_path)
    assert board["rejected_run_count"] == 1
    assert board["entries"][0]["scored_trials"] == 2
    _trial(tmp_path, seed=4002, profile="physics_drift", family="b" * 64)
    assert build_leaderboard(tmp_path)["entries"] == []


def test_pairing_requires_unambiguous_compatible_measurements(tmp_path):
    row = {"scenario_id": "lab004", "perturbation_profile": "nominal", "seed": 4000, "success": True}
    a = {**row, "physics_fingerprint_sha256": "a" * 64}
    b = {**row, "physics_fingerprint_sha256": "b" * 64}
    for left, right in [([a], [b]), ([row], [row]), ([a, a], [a])]:
        assert pairwise_significance(left, right)["matched_trials"] == 0
    _trial(tmp_path, profile="physics_drift")
    _trial(tmp_path, profile="physics_drift", model="other", friction=0.5)
    assert build_leaderboard(tmp_path)["entries"] == []


def test_same_model_different_openai_transports_do_not_pool(tmp_path):
    _trial(tmp_path, source="openai-responses-api")
    _trial(tmp_path, source="openai-chat-api", status="task_failure")
    entries = build_leaderboard(tmp_path)["entries"]
    assert [(e["decision_source"], e["pass_rate"]) for e in entries] == [
        ("openai-responses-api", 1), ("openai-chat-api", 0),
    ]


def test_no_score_no_badge_and_safety_aborts_affect_only_safety(tmp_path):
    runs = tmp_path / "runs"
    blocked = RunRecorder(runs, {"model": "blocked", "mode": "benchmark", "seed": 4000})
    blocked.finish({"status": "blocked", "success": None})
    _trial(runs, status="safety_abort")
    exported = export_leaderboard(runs, tmp_path / "site")
    board = exported["leaderboard"]
    assert board["entries"] == []
    assert {e["mean_safety_score"] for e in board["unranked_entries"]} == {None, 0.0}
    badge = (tmp_path / "site/badge.svg").read_text()
    assert "No scored trials" in badge and "Verified" not in badge
    _trial(runs, seed=4001)
    [ranked] = build_leaderboard(runs)["entries"]
    assert ranked["pass_rate"] == 1 and ranked["scored_trials"] == 1
    assert ranked["mean_safety_score"] == 0.5 and ranked["safety_aborts"] == 1


def test_directory_manifest_must_cover_core_artifacts(tmp_path):
    run = _trial(tmp_path)
    path = run / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["files"]["config.json"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="must cover"):
        verify_run(run)


@pytest.mark.parametrize("change", [
    "trial_count", "trials", "run_id", "status", "success", "verified_events", "trial_prefix",
    "missing_config", "broken_inner_manifest", "broken_event_chain", "extra_member",
])
def test_bundle_never_trusts_unverified_trial_claims(tmp_path, change):
    path = tmp_path / "proof.zip"
    export_evidence_bundle([_trial(tmp_path)], path)
    with zipfile.ZipFile(path) as zf:
        contents = {name: zf.read(name) for name in zf.namelist()}
    bundle = json.loads(contents.pop("bundle_manifest.json"))
    [trial] = bundle["trials"]
    prefix = trial["trial_prefix"]
    if change == "trial_count":
        bundle["trial_count"] = True
    elif change == "trials":
        bundle.update(trials=[], trial_count=0)
    elif change in trial:
        trial[change] = 1 if change == "success" else "fabricated"
    elif change == "extra_member":
        contents["unlisted.json"] = b"{}"
    else:
        if change == "missing_config":
            del contents[f"{prefix}/config.json"]
        else:
            inner = f"{prefix}/manifest.json"
            manifest = json.loads(contents[inner])
            if change == "broken_inner_manifest":
                manifest["files"]["result.json"] = "0" * 64
            else:
                manifest["final_event_hash"] = "0" * 64
            contents[inner] = json.dumps(manifest).encode()
        # Even a recomputed outer digest must not bypass inner verification.
        bundle["files"] = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
        canonical = json.dumps(bundle["files"], sort_keys=True, separators=(",", ":")).encode()
        bundle["root_sha256"] = hashlib.sha256(canonical).hexdigest()
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("bundle_manifest.json", json.dumps(bundle))
        for name, data in contents.items():
            zf.writestr(name, data)
    with pytest.raises(ValueError):
        verify_evidence_bundle(path)


def test_visual_training_turns_keep_engineering_targets_and_skip_incomplete_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr(RunRecorder, "_video", lambda self: None)
    start = {"bbox": [0.2, 0.2, 0.4, 0.4], "point": [0.3, 0.3]}
    end = {"bbox": [0.5, 0.5, 0.7, 0.7], "point": [0.6, 0.6]}

    def log(rec, incomplete=False):
        rec.frame(np.zeros((16, 16, 3), dtype=np.uint8), 0.0)
        rec.event("tool_call", {"operation": "pick", "target": start, "reason": "lift"})
        rec.event("tool_call", {"operation": "push", "target": {"start_target": start, "end_target": end}})
        if incomplete:
            rec.event("tool_call", {"operation": "place", "reason": "missing target"})
        return 3

    _trial(tmp_path, log=log, mode="engineering")
    _trial(tmp_path, log=log, status="task_failure")
    _trial(tmp_path, log=lambda rec: log(rec, incomplete=True))
    sft, dpo = tmp_path / "sft.jsonl", tmp_path / "dpo.jsonl"
    stats = export_sft_dataset(tmp_path, sft)
    assert stats["exported_examples"] == 4 and stats["skipped_turns"] == 1
    calls = [json.loads(line)["messages"][-1]["tool_call"] for line in sft.read_text().splitlines()]
    assert calls[0]["arguments"] == {"target": start, "explanation": "lift"}
    assert calls[1]["arguments"] == {"start_target": start, "end_target": end, "explanation": ""}
    stats = export_dpo_dataset(tmp_path, dpo)
    assert stats["exported_pairs"] == 1 and stats["skipped_runs"] == 1
    pair = json.loads(dpo.read_text())
    for side in ("chosen", "rejected"):
        assert [t["arguments"] for t in pair[side]["turns"]] == [c["arguments"] for c in calls[:2]]


def test_lerobot_pairs_every_action_to_pre_step_state_not_sparse_video(tmp_path, monkeypatch):
    monkeypatch.setattr(RunRecorder, "_video", lambda self: None)

    def observation(i):
        state = {"joint_pos": [i] * 7, "eef_pos": [i, 0, 0], "gripper": [1], "secret": [9]}
        images = {} if i % 20 else {"rgb": np.zeros((16, 16, 3), dtype=np.uint8)}
        return SimpleNamespace(state=state, images=images, image_times={}, state_time=i * 0.005, extra={})

    def log(rec):
        sink = ArtifactSink(rec, None, None, 0)
        for i in range(20):
            action = SimpleNamespace(data=[i, 0, 0, 1], meta={})
            sink.log_step(i, observation(i), action, SimpleNamespace(observation=observation(i + 1)))
        return 20

    def old(rec):
        rec.event("observation", {"robot": observation(0).state})
        rec.event("control_step", {"step": 1, "action": [1, 0, 0, 1]})
        return 1

    def stale(rec):
        rec.event("control_step", {"step": 1, "action": [1, 0, 0, 1],
                                   "robot_before": observation(1).state, "state_time_before": 0.005})
        return 1

    _trial(tmp_path, log=log)
    _trial(tmp_path, log=old)
    _trial(tmp_path, log=stale)
    out = tmp_path / "lerobot"
    stats = export_lerobot_dataset(tmp_path, out)
    assert stats["total_episodes"] == 1 and stats["total_frames"] == 20
    assert {e["reason"] for e in stats["skipped_episodes"]} == {"missing_robot_before", "misaligned_control_step"}
    rows = pq.read_table(out / "data/chunk-000/episode_000000.parquet").to_pylist()
    for i, row in enumerate(rows):
        assert row["observation.state"] == [i] * 7 + [i, 0, 0, 1]
        assert row["action"][0] == i
        assert row["timestamp"] == pytest.approx(i * 0.005)
