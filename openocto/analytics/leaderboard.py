"""Statistical multi-model leaderboard, Pareto frontier, static HTML export, and certified proof bundles."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any
import zipfile

from openocto.analytics.taxonomy import summarize_run_telemetry
from openocto.reporting.outcomes import validate_outcome
from openocto.reporting.recorder import verify_run
from openocto.scenarios.suites import CAPABILITY_AXES, scenario_taxonomy


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval for binomial pass rates."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def pairwise_significance(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    """Matched-seed exact McNemar two-sided test across shared (scenario_id, seed, perturbation)."""
    map_a = {(r["scenario_id"], r["seed"], r["perturbation_profile"]): r for r in rows_a if isinstance(r.get("success"), bool)}
    map_b = {(r["scenario_id"], r["seed"], r["perturbation_profile"]): r for r in rows_b if isinstance(r.get("success"), bool)}
    shared = sorted(set(map_a) & set(map_b))
    n10 = n01 = n11 = n00 = 0
    for key in shared:
        a_ok = bool(map_a[key]["success"])
        b_ok = bool(map_b[key]["success"])
        if a_ok and b_ok:
            n11 += 1
        elif a_ok and not b_ok:
            n10 += 1
        elif not a_ok and b_ok:
            n01 += 1
        else:
            n00 += 1
    discordant = n10 + n01
    if discordant == 0:
        p_value = 1.0
    else:
        # Exact binomial two-sided McNemar p-value
        k = min(n10, n01)
        tail = sum(math.comb(discordant, i) for i in range(0, k + 1)) / (2 ** discordant)
        p_value = min(1.0, 2.0 * tail)
    return {
        "matched_trials": len(shared),
        "both_pass": n11,
        "a_only_pass": n10,
        "b_only_pass": n01,
        "both_fail": n00,
        "mcnemar_p_value": round(p_value, 6),
        "significant_at_0_05": bool(len(shared) >= 4 and p_value < 0.05),
    }


def _actor_label(row: dict[str, Any]) -> tuple[str, str]:
    mode = row.get("mode") or "unknown"
    if mode == "engineering":
        return ("engineering::reference", "Engineering Reference (Non-Model)")
    if mode == "assistant":
        op = row.get("model") or "unspecified"
        return (f"assistant::{op}", f"External Assistant / {op}")
    provider = row.get("provider") or row.get("decision_source") or "api"
    model = row.get("model") or "unknown"
    return (f"{mode}::{provider}::{model}", f"{model} ({provider})")


def build_leaderboard(
    root_dir: str | Path,
    *,
    include_engineering: bool = True,
    include_assistant: bool = True,
    require_verified: bool = True,
) -> dict[str, Any]:
    """Scan all finalized trials under root_dir and compute a verified multi-model leaderboard."""
    root = Path(root_dir).resolve()
    result_paths = sorted(root.rglob("result.json")) if root.exists() else []

    verified_rows: list[dict[str, Any]] = []
    rejected_runs: list[dict[str, Any]] = []
    physics_fingerprints_by_scenario: dict[str, set[str]] = defaultdict(set)

    for res_path in result_paths:
        run_dir = res_path.parent
        if any(part.startswith(".") for part in run_dir.relative_to(root).parts):
            continue
        try:
            record = json.loads(res_path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                raise ValueError("result.json is not an object")
            if require_verified:
                verify_run(run_dir)
                outcome = validate_outcome(record)
                if not outcome["valid"]:
                    raise ValueError("; ".join(outcome["issues"]))
            mode = record.get("mode")
            if mode == "engineering" and not include_engineering:
                continue
            if mode == "assistant" and not include_assistant:
                continue
            if mode == "sandbox":
                continue
            row = summarize_run_telemetry(run_dir, record)
            row["run_key"] = run_dir.relative_to(root).as_posix()
            verified_rows.append(row)
            if row.get("physics_fingerprint_sha256"):
                physics_fingerprints_by_scenario[f"{row['scenario_id']}@{row['perturbation_profile']}"].add(
                    str(row["physics_fingerprint_sha256"])
                )
        except Exception as exc:
            rejected_runs.append({"run_dir": str(run_dir), "error": f"{type(exc).__name__}: {exc}"})

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels: dict[str, str] = {}
    for row in verified_rows:
        actor_id, label = _actor_label(row)
        grouped[actor_id].append(row)
        labels[actor_id] = label

    entries: list[dict[str, Any]] = []
    scenario_ids_seen = sorted({r["scenario_id"] for r in verified_rows})

    for actor_id, rows in grouped.items():
        scored = [r for r in rows if isinstance(r.get("success"), bool)]
        nominal = [r for r in scored if r.get("perturbation_profile") == "nominal"]
        perturbed = [r for r in scored if r.get("perturbation_profile") != "nominal"]

        successes = sum(1 for r in scored if r["success"] is True)
        pass_rate = successes / len(scored) if scored else 0.0
        ci_low, ci_high = wilson_ci(successes, len(scored))

        mean_progress = sum(r["progress_score"] for r in scored) / len(scored) if scored else 0.0
        mean_safety = sum(r["safety_score"] for r in scored) / len(scored) if scored else 1.0
        mean_steps = sum(r["control_steps"] for r in scored) / len(scored) if scored else 0.0
        mean_wall = sum(r["wall_seconds"] for r in scored) / len(scored) if scored else 0.0
        mean_latency = sum(r["inference_seconds"] for r in scored) / len(scored) if scored else 0.0

        costs = [float(r["estimated_cost_usd"]) for r in scored if isinstance(r.get("estimated_cost_usd"), (int, float))]
        total_cost = sum(costs) if costs else None
        cost_per_trial = (total_cost / len(costs)) if costs else None
        cost_per_success = (total_cost / successes) if (total_cost is not None and successes > 0) else None

        # Per-scenario breakdown & tier-weighted score
        by_scenario: dict[str, dict[str, Any]] = {}
        weighted_num = weighted_den = 0.0
        for sid in scenario_ids_seen:
            s_rows = [r for r in scored if r["scenario_id"] == sid]
            if not s_rows:
                continue
            s_pass = sum(1 for r in s_rows if r["success"] is True)
            s_rate = s_pass / len(s_rows)
            tax = scenario_taxonomy(sid)
            weighted_num += s_rate * tax["weight"]
            weighted_den += tax["weight"]
            by_scenario[sid] = {
                "trials": len(s_rows),
                "successes": s_pass,
                "pass_rate": round(s_rate, 4),
                "mean_progress": round(sum(r["progress_score"] for r in s_rows) / len(s_rows), 4),
                "mean_steps": round(sum(r["control_steps"] for r in s_rows) / len(s_rows), 1),
            }

        # 5-Axis Capability Radar
        radar: dict[str, float | None] = {}
        for axis_key, _ in CAPABILITY_AXES:
            a_rows = [r for r in scored if r["axis"] == axis_key]
            radar[axis_key] = round(sum(1 for r in a_rows if r["success"] is True) / len(a_rows), 4) if a_rows else None

        # Failure taxonomy counts
        failure_counts = Counter(
            r["failure"]["primary_category"]
            for r in rows
            if r["failure"].get("primary_category")
        )

        # Robustness retention ratio
        nom_rate = (sum(1 for r in nominal if r["success"]) / len(nominal)) if nominal else None
        pert_rate = (sum(1 for r in perturbed if r["success"]) / len(perturbed)) if perturbed else None
        robustness_retention = round(pert_rate / nom_rate, 4) if (nom_rate and pert_rate is not None) else None

        # Composite score (0-100): 75% tier-weighted strict pass + 15% safety + 10% milestone progress
        tier_weighted = (weighted_num / weighted_den) if weighted_den > 0 else pass_rate
        composite = round(100.0 * (0.75 * tier_weighted + 0.15 * mean_safety + 0.10 * mean_progress), 2)

        sample_row = rows[0]
        entries.append(
            {
                "actor_id": actor_id,
                "label": labels[actor_id],
                "mode": sample_row.get("mode"),
                "provider": sample_row.get("provider"),
                "model": sample_row.get("model"),
                "is_model": sample_row.get("mode") != "engineering",
                "total_trials": len(rows),
                "scored_trials": len(scored),
                "successes": successes,
                "pass_rate": round(pass_rate, 4),
                "wilson_ci_95": [ci_low, ci_high],
                "tier_weighted_pass_rate": round(tier_weighted, 4),
                "composite_score": composite,
                "mean_progress_score": round(mean_progress, 4),
                "mean_safety_score": round(mean_safety, 4),
                "mean_control_steps": round(mean_steps, 1),
                "mean_wall_seconds": round(mean_wall, 2),
                "mean_inference_seconds": round(mean_latency, 2),
                "total_estimated_cost_usd": round(total_cost, 6) if total_cost is not None else None,
                "cost_per_trial_usd": round(cost_per_trial, 6) if cost_per_trial is not None else None,
                "cost_per_success_usd": round(cost_per_success, 6) if cost_per_success is not None else None,
                "robustness_retention": robustness_retention,
                "radar": radar,
                "by_scenario": by_scenario,
                "failure_breakdown": dict(failure_counts.most_common()),
                "pareto_cost_optimal": False,
            }
        )

    # Sort leaderboard: real models ranked by composite_score & pass_rate; engineering clearly tagged
    entries.sort(key=lambda e: (e["composite_score"], e["pass_rate"], e["scored_trials"]), reverse=True)
    for rank, entry in enumerate(entries, start=1):
        entry["rank"] = rank

    # Mark Cost-vs-Accuracy Pareto frontier among entries with cost estimates
    costed = [e for e in entries if e["cost_per_trial_usd"] is not None and e["is_model"]]
    costed.sort(key=lambda e: (e["cost_per_trial_usd"], -e["pass_rate"]))
    best_rate = -1.0
    for entry in costed:
        if entry["pass_rate"] > best_rate:
            entry["pareto_cost_optimal"] = True
            best_rate = entry["pass_rate"]

    # Pairwise significance between top 5 actors
    pairwise: list[dict[str, Any]] = []
    top_ids = [e["actor_id"] for e in entries[:5]]
    for i in range(len(top_ids)):
        for j in range(i + 1, len(top_ids)):
            a, b = top_ids[i], top_ids[j]
            sig = pairwise_significance(grouped[a], grouped[b])
            if sig["matched_trials"] > 0:
                pairwise.append({"actor_a": labels[a], "actor_b": labels[b], **sig})

    # Physics drift warning if multiple physics fingerprints exist for the same scenario+perturbation
    physics_warnings = [
        f"{key} has {len(fps)} distinct recorded physics fingerprints (not silently pooled)"
        for key, fps in sorted(physics_fingerprints_by_scenario.items())
        if len(fps) > 1
    ]

    return {
        "schema": "openocto-leaderboard-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "root_dir": str(root),
        "verified_trial_count": len(verified_rows),
        "rejected_run_count": len(rejected_runs),
        "scenarios": scenario_ids_seen,
        "capability_axes": [{"key": k, "label": lbl} for k, lbl in CAPABILITY_AXES],
        "physics_warnings": physics_warnings,
        "entries": entries,
        "pairwise_significance": pairwise,
        "rejected_runs": rejected_runs[:50],
    }


def render_badge_svg(title: str, value: str, *, color: str = "#0ea5a4") -> str:
    """Generate a crisp SVG verification badge for GitHub READMEs and model cards."""
    t_esc = html.escape(title)
    v_esc = html.escape(value)
    w1 = max(78, len(title) * 7 + 16)
    w2 = max(66, len(value) * 7 + 18)
    total = w1 + w2
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="22" role="img" aria-label="{t_esc}: {v_esc}">'
        f'<linearGradient id="s" x2="0" y2="100%"><stop offset="0" stop-color="#fff" stop-opacity=".08"/>'
        f'<stop offset="1" stop-opacity=".15"/></linearGradient>'
        f'<clipPath id="r"><rect width="{total}" height="22" rx="4" fill="#fff"/></clipPath>'
        f'<g clip-path="url(#r)">'
        f'<rect width="{w1}" height="22" fill="#182633"/>'
        f'<rect x="{w1}" width="{w2}" height="22" fill="{color}"/>'
        f'<rect width="{total}" height="22" fill="url(#s)"/></g>'
        f'<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,sans-serif" font-size="11">'
        f'<text x="{w1 / 2:.1f}" y="15">{t_esc}</text>'
        f'<text x="{w1 + w2 / 2:.1f}" y="15" font-weight="bold">{v_esc}</text></g></svg>'
    )


def export_leaderboard(root_dir: str | Path, output_dir: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Export static standalone leaderboard.json, leaderboard.html, and badge.svg."""
    board = build_leaderboard(root_dir, **kwargs)
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "leaderboard.json").write_text(json.dumps(board, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    top = board["entries"][0] if board["entries"] else None
    badge_val = f"{top['composite_score']:.1f} ({top['pass_rate'] * 100:.0f}%)" if top else "No Runs"
    (out / "badge.svg").write_text(render_badge_svg("OpenOcto Verified", badge_val), encoding="utf-8")

    rows_html = ""
    for e in board["entries"]:
        ci = e["wilson_ci_95"]
        cost_str = f"${e['cost_per_trial_usd']:.4f}" if e["cost_per_trial_usd"] is not None else "—"
        pareto = ' <span class="pill">Pareto</span>' if e["pareto_cost_optimal"] else ""
        rows_html += (
            f"<tr><td>#{e['rank']}</td><td><strong>{html.escape(e['label'])}</strong>{pareto}</td>"
            f"<td>{e['composite_score']:.1f}</td>"
            f"<td>{e['pass_rate'] * 100:.1f}% <small>[{ci[0] * 100:.0f}–{ci[1] * 100:.0f}%]</small></td>"
            f"<td>{e['mean_progress_score'] * 100:.1f}%</td>"
            f"<td>{e['mean_safety_score'] * 100:.1f}%</td>"
            f"<td>{e['scored_trials']}</td><td>{e['mean_control_steps']:.0f}</td><td>{cost_str}</td></tr>"
        )
    if not rows_html:
        rows_html = '<tr><td colspan="9">No verified trials found.</td></tr>'

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenOcto Verified Embodied Benchmark Leaderboard</title>
<style>
body{{font-family:Inter,system-ui,sans-serif;background:#0b1219;color:#dce7ee;margin:0;padding:32px}}
.wrap{{max-width:1280px;margin:auto}}h1{{margin:0 0 8px;font-size:28px}}
.sub{{color:#8da8b9;margin-bottom:24px}}table{{width:100%;border-collapse:collapse;background:#131f2a;border:1px solid #2b3f4f;border-radius:8px;overflow:hidden}}
th,td{{padding:12px 14px;border-bottom:1px solid #233443;text-align:left;font-size:13px}}th{{color:#8da8b9;background:#0f1922}}
.pill{{background:#14534f;color:#8cf2e8;padding:2px 7px;border-radius:10px;font-size:11px;margin-left:6px}}
small{{color:#8da8b9}}pre{{background:#131f2a;padding:16px;border-radius:6px;overflow:auto;font-size:12px}}
</style></head><body><div class="wrap">
<h1>OpenOcto Embodied Benchmark Leaderboard</h1>
<p class="sub">Generated {html.escape(board['generated_at_utc'])} · {board['verified_trial_count']} cryptographically verified physical trials · MuJoCo contact physics + independent scorers</p>
<table><thead><tr><th>Rank</th><th>Model / Operator</th><th>Composite</th><th>Strict Pass (95% CI)</th><th>Progress</th><th>Safety</th><th>Trials</th><th>Mean Steps</th><th>Est. $/Trial</th></tr></thead>
<tbody>{rows_html}</tbody></table>
<h2 style="margin-top:32px">Machine-Readable Evidence</h2>
<p><a href="leaderboard.json" style="color:#6ee7df">leaderboard.json</a> · <a href="badge.svg" style="color:#6ee7df">badge.svg</a></p>
</div></body></html>"""
    (out / "leaderboard.html").write_text(page, encoding="utf-8")
    return {
        "leaderboard": board,
        "json_path": str(out / "leaderboard.json"),
        "html_path": str(out / "leaderboard.html"),
        "badge_path": str(out / "badge.svg"),
    }


def export_evidence_bundle(
    run_dirs: list[str | Path],
    bundle_path: str | Path,
    *,
    include_videos: bool = False,
) -> dict[str, Any]:
    """Package verified trials into a single tamper-evident .zip proof bundle with root SHA-256 attestation."""
    verified_entries: list[dict[str, Any]] = []
    dest = Path(bundle_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}

    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, raw_dir in enumerate(run_dirs):
            rdir = Path(raw_dir).resolve()
            verification = verify_run(rdir)
            result = json.loads((rdir / "result.json").read_text(encoding="utf-8"))
            outcome = validate_outcome(result)
            if not outcome["valid"]:
                raise ValueError(f"Run {rdir.name} failed outcome consistency: {outcome['issues']}")
            prefix = f"trials/{idx:03d}_{rdir.name}"
            for rel_name in ("config.json", "result.json", "manifest.json", "events.jsonl", "report.html"):
                src = rdir / rel_name
                if src.is_file():
                    data = src.read_bytes()
                    arc = f"{prefix}/{rel_name}"
                    zf.writestr(arc, data)
                    file_hashes[arc] = hashlib.sha256(data).hexdigest()
            if include_videos and (rdir / "video.mp4").is_file():
                data = (rdir / "video.mp4").read_bytes()
                arc = f"{prefix}/video.mp4"
                zf.writestr(arc, data)
                file_hashes[arc] = hashlib.sha256(data).hexdigest()
            verified_entries.append(
                {
                    "trial_prefix": prefix,
                    "run_id": result.get("run_id") or rdir.name,
                    "scenario_id": result.get("scenario_id"),
                    "seed": result.get("seed"),
                    "mode": result.get("mode"),
                    "model": result.get("model"),
                    "status": result.get("status"),
                    "success": result.get("success"),
                    "physics_fingerprint_sha256": (result.get("physics_fingerprint") or {}).get("sha256"),
                    "verified_files": verification["files"],
                    "verified_events": verification["events"],
                }
            )

        canonical_files = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
        root_sha256 = hashlib.sha256(canonical_files).hexdigest()
        attestation = {
            "schema": "openocto-evidence-bundle-v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "trial_count": len(verified_entries),
            "root_sha256": root_sha256,
            "trials": verified_entries,
            "files": file_hashes,
        }
        zf.writestr("bundle_manifest.json", json.dumps(attestation, indent=2, ensure_ascii=False) + "\n")

    return {"bundle_path": str(dest), "trial_count": len(verified_entries), "root_sha256": root_sha256}


def verify_evidence_bundle(bundle_path: str | Path) -> dict[str, Any]:
    """Independently verify a tamper-evident OpenOcto proof bundle (.zip)."""
    src = Path(bundle_path).resolve()
    if not src.is_file():
        raise ValueError(f"Evidence bundle not found: {src}")
    with zipfile.ZipFile(src, "r") as zf:
        manifest = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))
        if manifest.get("schema") != "openocto-evidence-bundle-v1":
            raise ValueError("Unsupported evidence bundle schema")
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise ValueError("Bundle manifest has no covered files")
        for arc, expected_hash in files.items():
            actual = hashlib.sha256(zf.read(arc)).hexdigest()
            if actual != expected_hash:
                raise ValueError(f"Bundle integrity violation: {arc} hash mismatch")
        canonical_files = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
        expected_root = hashlib.sha256(canonical_files).hexdigest()
        if manifest.get("root_sha256") != expected_root:
            raise ValueError("Bundle root_sha256 mismatch")
        # Also verify every bundled trial's internal hash-chained events.jsonl and outcome consistency
        for trial in manifest.get("trials", ()):
            prefix = trial["trial_prefix"]
            result = json.loads(zf.read(f"{prefix}/result.json").decode("utf-8"))
            outcome = validate_outcome(result)
            if not outcome["valid"]:
                raise ValueError(f"Bundled trial {prefix} outcome invalid: {outcome['issues']}")
            prev = "0" * 64
            for line in zf.read(f"{prefix}/events.jsonl").decode("utf-8").splitlines():
                rec = json.loads(line)
                dig = rec.pop("sha256")
                if rec["previous_hash"] != prev:
                    raise ValueError(f"Broken event chain inside bundle trial {prefix}")
                calc = hashlib.sha256(
                    json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
                ).hexdigest()
                if calc != dig:
                    raise ValueError(f"Broken event hash inside bundle trial {prefix}")
                prev = dig
    return {
        "valid": True,
        "schema": manifest["schema"],
        "trial_count": manifest["trial_count"],
        "file_count": len(files),
        "root_sha256": manifest["root_sha256"],
    }
