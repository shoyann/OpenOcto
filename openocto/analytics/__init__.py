"""Deep diagnostic telemetry, failure attribution, statistical leaderboard, and evidence bundles."""
from .taxonomy import FailureAttribution, classify_failure, extract_grounding_timeline, summarize_run_telemetry
from .leaderboard import (
    build_leaderboard,
    export_evidence_bundle,
    export_leaderboard,
    pairwise_significance,
    render_badge_svg,
    verify_evidence_bundle,
    wilson_ci,
)

__all__ = [
    "FailureAttribution",
    "classify_failure",
    "extract_grounding_timeline",
    "summarize_run_telemetry",
    "build_leaderboard",
    "export_leaderboard",
    "render_badge_svg",
    "export_evidence_bundle",
    "verify_evidence_bundle",
    "pairwise_significance",
    "wilson_ci",
]
