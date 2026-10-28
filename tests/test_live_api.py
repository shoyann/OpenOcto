"""Explicit opt-in only. These are paid integration tests, never offline fixtures."""
import os

import pytest

from openocto.config import Settings

pytestmark = pytest.mark.live_api


@pytest.mark.skipif(
    os.getenv("OPENOCTO_RUN_LIVE_TESTS") != "1"
    or os.getenv("OPENOCTO_ALLOW_PAID_API", "").lower() not in {"1", "true", "yes"}
    or not os.getenv("OPENAI_API_KEY"),
    reason="Requires key, paid-usage authorization, and OPENOCTO_RUN_LIVE_TESTS=1",
)
def test_real_gpt_visual_manipulation_pipeline(tmp_path):
    from openocto.evaluation.runner import run_episode

    settings = Settings.from_env(mode="benchmark", seed=1000, output_dir=tmp_path)
    result = run_episode(settings)
    assert result["live_model"] is True
    assert result["model_calls"] > 0
    assert result["control_steps"] > 0
    assert result["status"] in {"success", "task_failure", "budget_exhausted"}
    # This exercises the live integration. A separate ten-seed benchmark with
    # >=1 independently scored success is still required for V0.1 acceptance.
