"""Versioned API cost estimation and local estimated USD limits.

Estimated costs are computed explicitly from measured token usage and a versioned
pricing table, and are always kept distinct from provider-billed `api_cost_usd`.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any

from openocto.agents.contracts import TechnicalAbort

PRICING_TABLE_VERSION = "2026-12-v1"


@dataclass(frozen=True)
class ModelPricing:
    input_per_million: float
    output_per_million: float
    provider: str
    cached_input_per_million: float | None = None


# Transparent reference rates (USD per 1M tokens). Longest prefix match applies.
# Custom overrides always take precedence when supplied by the user.
PRICING_TABLE: dict[str, ModelPricing] = {
    # OpenAI
    "gpt-6.1-sol": ModelPricing(5.00, 20.00, "openai", 1.25),
    "gpt-6": ModelPricing(5.00, 20.00, "openai", 1.25),
    "gpt-5.4": ModelPricing(3.00, 12.00, "openai", 0.75),
    "gpt-5-mini": ModelPricing(0.40, 1.60, "openai", 0.10),
    "gpt-5": ModelPricing(2.50, 10.00, "openai", 0.625),
    "gpt-4.1-mini": ModelPricing(0.40, 1.60, "openai", 0.10),
    "gpt-4.1-nano": ModelPricing(0.10, 0.40, "openai", 0.025),
    "gpt-4.1": ModelPricing(2.00, 8.00, "openai", 0.50),
    "gpt-4o-mini": ModelPricing(0.15, 0.60, "openai", 0.075),
    "gpt-4o": ModelPricing(2.50, 10.00, "openai", 1.25),
    "o4-mini": ModelPricing(1.10, 4.40, "openai", 0.275),
    "o3-mini": ModelPricing(1.10, 4.40, "openai", 0.55),
    "o3": ModelPricing(2.00, 8.00, "openai", 0.50),
    # Anthropic
    "claude-opus-4-6": ModelPricing(15.00, 75.00, "anthropic", 1.50),
    "claude-sonnet-4-6": ModelPricing(3.00, 15.00, "anthropic", 0.30),
    "claude-opus-4": ModelPricing(15.00, 75.00, "anthropic", 1.50),
    "claude-sonnet-4": ModelPricing(3.00, 15.00, "anthropic", 0.30),
    "claude-3-7-sonnet": ModelPricing(3.00, 15.00, "anthropic", 0.30),
    "claude-3-5-sonnet": ModelPricing(3.00, 15.00, "anthropic", 0.30),
    "claude-3-5-haiku": ModelPricing(0.80, 4.00, "anthropic", 0.08),
    "claude-haiku-4": ModelPricing(0.80, 4.00, "anthropic", 0.08),
    # Google Gemini
    "gemini-3-pro": ModelPricing(2.50, 15.00, "gemini", 0.625),
    "gemini-3-flash": ModelPricing(0.30, 1.20, "gemini", 0.075),
    "gemini-2.5-pro": ModelPricing(1.25, 10.00, "gemini", 0.3125),
    "gemini-2.5-flash": ModelPricing(0.15, 0.60, "gemini", 0.0375),
    # Open-weight / hosted VLMs (typical hosted API rates)
    "qwen3-vl": ModelPricing(0.40, 1.20, "openai-compat"),
    "qwen2.5-vl-72b": ModelPricing(0.40, 1.20, "openai-compat"),
    "qwen2.5-vl-7b": ModelPricing(0.10, 0.30, "openai-compat"),
    "qwen-vl-max": ModelPricing(0.80, 2.40, "openai-compat"),
    "deepseek-vl": ModelPricing(0.27, 1.10, "openai-compat"),
    "llama-4-maverick": ModelPricing(0.20, 0.60, "openai-compat"),
    "llama-4-scout": ModelPricing(0.10, 0.30, "openai-compat"),
    "glm-4v": ModelPricing(0.50, 1.50, "openai-compat"),
    "kimi-vl": ModelPricing(0.30, 1.00, "openai-compat"),
    # Local inference / VLA servers
    "vla-http": ModelPricing(0.0, 0.0, "vla-http"),
    "ollama": ModelPricing(0.0, 0.0, "openai-compat"),
    "local": ModelPricing(0.0, 0.0, "openai-compat"),
}


def _normalize_model_key(model: str) -> str:
    cleaned = model.strip().lower()
    for prefix in ("openai/", "anthropic/", "google/", "gemini/", "openrouter/", "qwen/", "meta-llama/", "deepseek/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix):]
    return cleaned


def lookup_pricing(model: str) -> tuple[str | None, ModelPricing | None]:
    """Longest-prefix lookup against the versioned reference pricing table."""
    if not model or not isinstance(model, str):
        return None, None
    key = _normalize_model_key(model)
    best_key: str | None = None
    best_pricing: ModelPricing | None = None
    for candidate, pricing in PRICING_TABLE.items():
        if key == candidate or key.startswith(candidate + "-") or key.startswith(candidate + ":") or key.startswith(candidate + "/"):
            if best_key is None or len(candidate) > len(best_key):
                best_key, best_pricing = candidate, pricing
    return best_key, best_pricing


def estimate_cost_usd(
    model: str,
    usage: dict[str, Any] | None,
    *,
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
) -> dict[str, Any]:
    """Estimate USD cost from measured token counts without fabricating billing claims."""
    if not usage or not isinstance(usage, dict):
        return {
            "estimated_cost_usd": None,
            "pricing_table_version": PRICING_TABLE_VERSION,
            "matched_model": None,
            "basis": "no_usage_recorded",
        }
    input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    cached_tokens = int(usage.get("cached_input_tokens") or 0)
    billable_input = max(0, input_tokens - cached_tokens)

    if input_price_per_million is not None and output_price_per_million is not None:
        cost = (input_tokens * input_price_per_million + output_tokens * output_price_per_million) / 1_000_000.0
        return {
            "estimated_cost_usd": round(cost, 8),
            "pricing_table_version": PRICING_TABLE_VERSION,
            "matched_model": model,
            "input_price_per_million": float(input_price_per_million),
            "output_price_per_million": float(output_price_per_million),
            "basis": "custom_override",
        }

    matched_key, pricing = lookup_pricing(model)
    if pricing is None:
        return {
            "estimated_cost_usd": None,
            "pricing_table_version": PRICING_TABLE_VERSION,
            "matched_model": None,
            "basis": "unknown_model_pricing",
        }
    cached_rate = pricing.cached_input_per_million if pricing.cached_input_per_million is not None else pricing.input_per_million
    cost = (
        billable_input * pricing.input_per_million
        + cached_tokens * cached_rate
        + output_tokens * pricing.output_per_million
    ) / 1_000_000.0
    return {
        "estimated_cost_usd": round(cost, 8),
        "pricing_table_version": PRICING_TABLE_VERSION,
        "matched_model": matched_key,
        "input_price_per_million": pricing.input_per_million,
        "output_price_per_million": pricing.output_per_million,
        "basis": "pricing_table",
    }


def estimate_trial_cost(
    model: str,
    *,
    expected_turns: int = 8,
    tokens_per_image: int = 1200,
    prompt_tokens_per_turn: int = 650,
    output_tokens_per_turn: int = 180,
) -> dict[str, Any]:
    """Pre-flight dry-run estimator for benchmark suite planning."""
    # Multi-turn conversation grows roughly quadratically on text context + linear on images
    input_tokens = sum(tokens_per_image + prompt_tokens_per_turn * (i + 1) // 2 for i in range(expected_turns))
    output_tokens = expected_turns * output_tokens_per_turn
    usage = {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens}
    est = estimate_cost_usd(model, usage)
    return {**est, "estimated_input_tokens": input_tokens, "estimated_output_tokens": output_tokens, "expected_turns": expected_turns}


class BudgetGuard:
    """One sequential budget ledger. The scheduler serializes capped trials."""

    def __init__(self, max_usd: float | None = None):
        if max_usd is not None and (not math.isfinite(max_usd) or max_usd <= 0):
            raise ValueError("max_usd must be positive when configured")
        self.max_usd = max_usd
        self.spent_usd = 0.0
        self.unmetered = False
        self.halted_reason = None

    def check_request(self, settings, messages: list[dict], tools: list[dict]) -> None:
        """Reserve room for the whole request against the configured tariff.

        Charge at least one token per serialized byte and pad image messages and
        provider framing. This is conservative local admission control; only a
        provider-side limit can guarantee a ceiling on an external invoice.
        """
        self.check()
        if self.max_usd is None:
            return
        serialized = json.dumps([messages, tools], ensure_ascii=False).encode("utf-8")
        images = sum(
            part.get("type") == "image_base64"
            for msg in messages if isinstance(msg.get("content"), list)
            for part in msg["content"] if isinstance(part, dict)
        )
        usage = {"input_tokens": len(serialized) + 1024 + 2048 * images,
                 "output_tokens": settings.max_output_tokens}
        estimate = estimate_cost_usd(
            settings.model, usage,
            input_price_per_million=getattr(settings, "input_price_per_million", None),
            output_price_per_million=getattr(settings, "output_price_per_million", None),
        )["estimated_cost_usd"]
        if estimate is None or not math.isfinite(estimate):
            self.halted_reason = "usd_budget_pricing_unknown"
            raise TechnicalAbort(self.halted_reason + ": request not sent")
        if estimate > self.remaining():
            self.halted_reason = "usd_budget_cap_reached"
            raise TechnicalAbort(self.halted_reason + ": insufficient remaining budget for next request")

    def record(self, delta_usd: float | None) -> float:
        if delta_usd is None or not math.isfinite(delta_usd) or delta_usd < 0:
            self.unmetered = True
            if self.max_usd is not None:
                self.halted_reason = "usd_budget_cost_unknown"
                raise TechnicalAbort(self.halted_reason + ": no further calls allowed")
        elif delta_usd > 0:
            self.spent_usd += float(delta_usd)
        return self.spent_usd

    def reconcile(self, result: dict[str, Any]) -> None:
        """Keep known charges even if a later request could not be metered."""
        cost = accounted_cost(result)
        if cost is not None:
            self.record(cost)
        if cost is None or result.get("cost_unverified"):
            self.unmetered = True

    def check(self) -> None:
        if self.max_usd is not None and self.unmetered:
            raise TechnicalAbort("usd_budget_cost_unknown: no further calls allowed")
        if self.max_usd is not None and self.spent_usd >= self.max_usd:
            self.halted_reason = "usd_budget_cap_reached"
            raise TechnicalAbort(
                f"usd_budget_cap_reached: spent=${self.spent_usd:.4f} >= cap=${self.max_usd:.4f}"
            )

    def remaining(self) -> float | None:
        if self.max_usd is None:
            return None
        return max(0.0, self.max_usd - self.spent_usd)


def accounted_cost(result: dict[str, Any]) -> float | None:
    """Return known spend. The separate cost_unverified flag denotes partial totals."""
    for key in ("budget_spent_usd", "api_cost_usd", "estimated_cost_usd"):
        value = result.get(key)
        if value is not None:
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                return None
            return float(value)
    if result.get("http_requests") or result.get("model_calls"):
        return None
    return 0.0
