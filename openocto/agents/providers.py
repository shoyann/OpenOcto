"""Universal multi-provider frontier VLM harness (OpenAI, Anthropic, Gemini, OpenRouter, local VLMs).

Preserves OpenOcto's strict information boundaries, deterministic grounding,
credential redaction, HTTP metering, and local estimated USD limits across every
model family without mutating the official OpenAI Responses transport in gpt.py.
"""
from __future__ import annotations

import base64
import copy
from dataclasses import dataclass
from io import BytesIO
from ipaddress import ip_address
import json
import os
import re
import time
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np
from PIL import Image
from inspect_robots import Action, ActionChunk, Observation, PolicyBase, PolicyConfig, PolicyInfo
from inspect_robots.errors import ConfigError

from openocto.agents.contracts import (
    Capability,
    TechnicalAbort,
    public_observation,
    redact,
    resolve_capability,
    validate_plan,
)
from openocto.agents.pricing import BudgetGuard, PRICING_TABLE_VERSION, estimate_cost_usd
from openocto.perception import RGBDFrame, VisualTarget, ground_target

SUPPORTED_PROVIDERS = (
    "auto",
    "openai",
    "openai-chat",
    "anthropic",
    "gemini",
    "openrouter",
    "openai-compat",
    "vla-http",
)

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openai-chat": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openrouter": "https://openrouter.ai/api/v1",
    "openai-compat": "http://127.0.0.1:8000/v1",
}

DEFAULT_API_KEY_ENVS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "openai-chat": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai-compat": "OPENOCTO_COMPAT_API_KEY",
    "vla-http": "OPENOCTO_VLA_API_KEY",
}


def resolve_provider(provider: str | None, model: str, api_base_url: str | None = None) -> str:
    """Infer canonical provider from explicit setting, URL, or model prefix."""
    if provider and provider != "auto":
        if provider not in SUPPORTED_PROVIDERS:
            raise ConfigError(f"Unsupported provider: {provider}; expected one of {SUPPORTED_PROVIDERS}")
        return provider
    lower = (model or "").strip().lower()
    if lower.startswith(("vla://", "vla-http://", "vla-http/")):
        return "vla-http"
    if lower.startswith("anthropic/") or lower.startswith("claude-"):
        return "anthropic"
    if lower.startswith(("google/", "gemini/", "gemini-")):
        return "gemini"
    if lower.startswith("openrouter/"):
        return "openrouter"
    if api_base_url and api_base_url.rstrip("/") != DEFAULT_BASE_URLS["openai"]:
        return "openai-compat"
    if lower.startswith(("openai/", "gpt-", "o3", "o4")):
        return "openai"
    if lower.startswith(("qwen", "deepseek", "llama", "glm", "kimi", "internvl", "ollama/", "vllm/")):
        return "openai-compat"
    return "openai-chat"


def strip_provider_prefix(model: str) -> str:
    for prefix in ("openai/", "anthropic/", "google/", "gemini/", "openrouter/", "vla-http/", "ollama/", "vllm/"):
        if model.lower().startswith(prefix):
            return model[len(prefix):]
    return model


def provider_api_key(provider: str, api_key_env: str | None = None, *, endpoint: str | None = None) -> str | None:
    """Bind ambient credentials to one provider and a trusted destination."""
    if provider in {"openai-compat", "vla-http"}:
        # An arbitrary URL from a CLI override or UI request is not authority
        # to send the credential configured for a different server.
        trusted = os.environ.get("OPENOCTO_API_BASE_URL")
        if not trusted or not endpoint:
            return None
        try:
            if validated_endpoint(provider, trusted) != validated_endpoint(provider, endpoint):
                return None
        except ConfigError:
            return None
    expected = DEFAULT_API_KEY_ENVS.get(provider)
    env_name = api_key_env or expected
    if not env_name:
        return None
    reserved = set(DEFAULT_API_KEY_ENVS.values()) | {"GOOGLE_API_KEY"}
    if env_name in reserved and env_name != expected and not (provider == "gemini" and env_name == "GOOGLE_API_KEY"):
        return None
    value = os.environ.get(env_name)
    if not value and provider == "gemini" and not api_key_env:
        value = os.environ.get("GOOGLE_API_KEY")
    return value


def validated_endpoint(provider: str, url: str | None) -> str:
    """Only explicitly configurable clients may use a non-standard address."""
    default = DEFAULT_BASE_URLS.get(provider)
    base = (url or default or "").rstrip("/")
    if provider == "vla-http":
        base = re.sub(r"^vla(?:-http)?://", "http://", base)
    elif provider != "openai-compat" and (not default or base != default):
        raise ConfigError("Provider does not accept a custom API endpoint")
    try:
        endpoint = httpx.URL(base)
    except (httpx.InvalidURL, ValueError) as exc:
        raise ConfigError("Invalid provider API endpoint") from exc
    if (endpoint.scheme not in ("http", "https") or not endpoint.host or endpoint.userinfo
            or endpoint.query or endpoint.fragment):
        raise ConfigError("Expected an HTTP(S) API base URL without credentials, query or fragment")
    return str(endpoint)


def is_loopback_url(url: str) -> bool:
    host = httpx.URL(url).host
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def redact_all_secrets(value: Any) -> Any:
    """Scrub all configured provider API keys and common credential shapes."""
    cleaned = redact(value)
    extra_keys = tuple(
        filter(
            None,
            (
                os.environ.get("ANTHROPIC_API_KEY"),
                os.environ.get("GEMINI_API_KEY"),
                os.environ.get("GOOGLE_API_KEY"),
                os.environ.get("OPENROUTER_API_KEY"),
                os.environ.get("OPENOCTO_COMPAT_API_KEY"),
                os.environ.get("OPENOCTO_VLA_API_KEY"),
            ),
        )
    )
    return _scrub_extra(cleaned, extra_keys)


def _scrub_extra(value: Any, secrets: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"\bsk-ant-[A-Za-z0-9_-]{8,}", "[REDACTED]", value)
        value = re.sub(r"\bAIza[A-Za-z0-9_-]{16,}", "[REDACTED]", value)
        return value
    if isinstance(value, dict):
        return {
            str(k): (
                "[REDACTED]"
                if str(k).lower() in {"authorization", "api_key", "x-api-key", "x-goog-api-key", "anthropic_api_key", "gemini_api_key", "openrouter_api_key"}
                else _scrub_extra(v, secrets)
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_scrub_extra(v, secrets) for v in value]
    return value


def encode_rgb_base64(rgb: np.ndarray) -> str:
    stream = BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def extended_tool_schemas(capabilities: tuple[Capability, ...]) -> list[dict[str, Any]]:
    """Generate strict JSON schemas supporting single-target, dual-target (push), and yaw."""
    target_schema = {
        "type": "object",
        "properties": {
            "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
            "point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        },
        "required": ["bbox", "point"],
        "additionalProperties": False,
    }
    schemas: list[dict[str, Any]] = []
    for cap in capabilities:
        props: dict[str, Any] = {"explanation": {"type": "string", "maxLength": 500}}
        required = ["explanation"]
        if cap.operation == "push":
            props["start_target"] = copy.deepcopy(target_schema)
            props["end_target"] = copy.deepcopy(target_schema)
            required.extend(["start_target", "end_target"])
        elif cap.requires_target:
            props["target"] = copy.deepcopy(target_schema)
            required.append("target")
            if getattr(cap, "supports_yaw", False):
                props["yaw_deg"] = {"type": "number", "minimum": -90.0, "maximum": 90.0}
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": cap.name,
                    "description": cap.description,
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": required,
                        "additionalProperties": False,
                    },
                },
            }
        )
    return schemas


@dataclass(frozen=True)
class NormalizedToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ProviderResponse:
    content: str | None
    tool_calls: tuple[NormalizedToolCall, ...]
    usage: dict[str, int]
    http_status: int
    provider_model: str | None = None
    reported_cost_usd: float | None = None
    usage_complete: bool = True


def _token_count(value: Any) -> bool:
    return type(value) is int and value >= 0


class UniversalModelClient:
    """HTTP transport for OpenAI Chat, Anthropic Messages, Gemini, OpenRouter, and local VLMs."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: str | None = None,
        api_base_url: str | None = None,
        max_output_tokens: int = 4096,
        timeout_s: float = 60.0,
        max_retries: int = 2,
        reasoning_effort: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.provider = provider
        self.model = strip_provider_prefix(model)
        self.raw_model = model
        self.api_key = api_key or ""
        self.api_base_url = validated_endpoint(provider, api_base_url)
        self.max_output_tokens = max_output_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.reasoning_effort = reasoning_effort
        self._client = httpx.Client(timeout=timeout_s, transport=transport)
        self.calls = 0
        self.usage: dict[str, int] = {}
        self.last_status: int | None = None
        self.reported_cost_usd: float = 0.0
        self.has_reported_cost = False

    def _accumulate_usage(self, usage: dict[str, int], reported_cost: float | None = None) -> None:
        for key, value in usage.items():
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                self.usage[key] = self.usage.get(key, 0) + value
        if reported_cost is not None and reported_cost >= 0:
            self.reported_cost_usd += float(reported_cost)
            self.has_reported_cost = True

    def _post_with_retry(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self.calls += 1
            try:
                response = self._client.post(url, headers=headers, json=payload)
                self.last_status = response.status_code
                if response.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(min(2.0 ** attempt * 0.5, 4.0))
                    continue
                response.raise_for_status()
                return response
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < self.max_retries and (self.last_status in (None, 429, 500, 502, 503, 504)):
                    time.sleep(min(2.0 ** attempt * 0.5, 4.0))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ProviderResponse:
        if self.provider == "anthropic":
            return self._complete_anthropic(messages, tools)
        if self.provider == "gemini":
            return self._complete_gemini(messages, tools)
        return self._complete_openai_chat(messages, tools)

    def _complete_openai_chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ProviderResponse:
        url = f"{self.api_base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/shoyann/OpenOcto"
            headers["X-Title"] = "OpenOcto Embodied Benchmark"

        converted = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content")
            if role == "assistant" and msg.get("tool_calls"):
                converted.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {"name": tc["name"], "arguments": tc["arguments"]},
                            }
                            for tc in msg["tool_calls"]
                        ],
                    }
                )
            elif role == "tool":
                converted.append({"role": "tool", "tool_call_id": msg["tool_call_id"], "content": str(content)})
            elif isinstance(content, list):
                parts = []
                for part in content:
                    if part.get("type") == "text":
                        parts.append({"type": "text", "text": part["text"]})
                    elif part.get("type") == "image_base64":
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{part['data']}"},
                            }
                        )
                converted.append({"role": role, "content": parts})
            else:
                converted.append({"role": role, "content": content})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": converted,
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": self.max_output_tokens,
        }
        if self.provider in ("openai", "openai-chat"):
            payload["parallel_tool_calls"] = False
            if self.model.startswith(("gpt-5", "gpt-6", "o3", "o4")):
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                if self.reasoning_effort:
                    payload["reasoning_effort"] = self.reasoning_effort

        response = self._post_with_retry(url, headers, payload)
        data = response.json()
        choice = (data.get("choices") or [{}])[0].get("message", {})
        raw_calls = choice.get("tool_calls") or []
        tool_calls = tuple(
            NormalizedToolCall(
                id=str(tc.get("id") or f"call_{i}"),
                name=str(tc["function"]["name"]),
                arguments=tc["function"]["arguments"] if isinstance(tc["function"]["arguments"], str) else json.dumps(tc["function"]["arguments"]),
            )
            for i, tc in enumerate(raw_calls)
            if isinstance(tc, dict) and isinstance(tc.get("function"), dict)
        )
        raw_usage = data.get("usage") or {}
        usage = {
            "input_tokens": int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0),
            "output_tokens": int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0),
            "total_tokens": int(raw_usage.get("total_tokens") or 0),
        }
        if not usage["total_tokens"]:
            usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        reported_cost = raw_usage.get("cost")
        if type(reported_cost) not in (float, int):
            reported_cost = None
        self._accumulate_usage(usage, float(reported_cost) if isinstance(reported_cost, (int, float)) else None)
        return ProviderResponse(
            content=choice.get("content"),
            tool_calls=tool_calls,
            usage=usage,
            http_status=response.status_code,
            provider_model=data.get("model"),
            usage_complete=(_token_count(raw_usage.get("prompt_tokens", raw_usage.get("input_tokens")))
                            and _token_count(raw_usage.get("completion_tokens", raw_usage.get("output_tokens")))),
            reported_cost_usd=float(reported_cost) if isinstance(reported_cost, (int, float)) else None,
        )

    def _complete_anthropic(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ProviderResponse:
        url = f"{self.api_base_url}/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        system_chunks: list[str] = []
        converted: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            content = msg.get("content")
            if role == "system":
                system_chunks.append(str(content))
                continue
            if role == "tool":
                block = {"type": "tool_result", "tool_use_id": msg["tool_call_id"], "content": str(content)}
                if converted and converted[-1]["role"] == "user" and isinstance(converted[-1]["content"], list):
                    converted[-1]["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})
                continue
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if content:
                    blocks.append({"type": "text", "text": str(content)})
                for tc in msg.get("tool_calls") or ():
                    try:
                        parsed_input = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else tc["arguments"]
                    except ValueError:
                        parsed_input = {}
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": parsed_input})
                converted.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
                continue
            if isinstance(content, list):
                blocks = []
                for part in content:
                    if part.get("type") == "text":
                        blocks.append({"type": "text", "text": part["text"]})
                    elif part.get("type") == "image_base64":
                        blocks.append(
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/png", "data": part["data"]},
                            }
                        )
                if converted and converted[-1]["role"] == "user" and isinstance(converted[-1]["content"], list):
                    converted[-1]["content"].extend(blocks)
                else:
                    converted.append({"role": "user", "content": blocks})
            else:
                block = {"type": "text", "text": str(content)}
                if converted and converted[-1]["role"] == "user" and isinstance(converted[-1]["content"], list):
                    converted[-1]["content"].append(block)
                else:
                    converted.append({"role": "user", "content": [block]})

        anthropic_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools
        ]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "system": "\n\n".join(system_chunks),
            "messages": converted,
            "tools": anthropic_tools,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
        }
        response = self._post_with_retry(url, headers, payload)
        data = response.json()
        text_parts: list[str] = []
        tool_calls: list[NormalizedToolCall] = []
        for block in data.get("content") or ():
            if block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    NormalizedToolCall(
                        id=str(block["id"]),
                        name=str(block["name"]),
                        arguments=json.dumps(block.get("input", {}), allow_nan=False),
                    )
                )
        raw_usage = data.get("usage") or {}
        usage = {
            "input_tokens": (int(raw_usage.get("input_tokens") or 0)
                             + int(raw_usage.get("cache_read_input_tokens") or 0)
                             + int(raw_usage.get("cache_creation_input_tokens") or 0)),
            "output_tokens": int(raw_usage.get("output_tokens") or 0),
            "cached_input_tokens": int(raw_usage.get("cache_read_input_tokens") or 0),
        }
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        self._accumulate_usage(usage)
        return ProviderResponse(
            content="\n".join(text_parts) if text_parts else None,
            tool_calls=tuple(tool_calls),
            usage=usage,
            http_status=response.status_code,
            provider_model=data.get("model"),
            usage_complete=(_token_count(raw_usage.get("input_tokens"))
                            and _token_count(raw_usage.get("output_tokens"))),
        )

    def _complete_gemini(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ProviderResponse:
        url = f"{self.api_base_url}/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        system_chunks: list[str] = []
        contents: list[dict[str, Any]] = []
        tool_name_by_id: dict[str, str] = {}

        for msg in messages:
            role = msg["role"]
            content = msg.get("content")
            if role == "system":
                system_chunks.append(str(content))
                continue
            if role == "assistant":
                parts: list[dict[str, Any]] = []
                if content:
                    parts.append({"text": str(content)})
                for tc in msg.get("tool_calls") or ():
                    tool_name_by_id[tc["id"]] = tc["name"]
                    try:
                        parsed = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else tc["arguments"]
                    except ValueError:
                        parsed = {}
                    parts.append({"functionCall": {"name": tc["name"], "args": parsed}})
                contents.append({"role": "model", "parts": parts or [{"text": ""}]})
                continue
            if role == "tool":
                fn_name = tool_name_by_id.get(msg["tool_call_id"], "tool")
                try:
                    resp_obj = json.loads(str(content))
                    if not isinstance(resp_obj, dict):
                        resp_obj = {"result": resp_obj}
                except ValueError:
                    resp_obj = {"result": str(content)}
                part = {"functionResponse": {"name": fn_name, "response": resp_obj}}
                contents.append({"role": "user", "parts": [part]})
                continue
            parts = []
            if isinstance(content, list):
                for item in content:
                    if item.get("type") == "text":
                        parts.append({"text": item["text"]})
                    elif item.get("type") == "image_base64":
                        parts.append({"inlineData": {"mimeType": "image/png", "data": item["data"]}})
            else:
                parts.append({"text": str(content)})
            contents.append({"role": "user", "parts": parts})

        declarations = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "parameters": _strip_additional_properties(t["function"]["parameters"]),
            }
            for t in tools
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "tools": [{"functionDeclarations": declarations}],
            "generationConfig": {"maxOutputTokens": self.max_output_tokens},
        }
        if system_chunks:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_chunks)}]}

        response = self._post_with_retry(url, headers, payload)
        data = response.json()
        candidate = (data.get("candidates") or [{}])[0]
        parts_out = candidate.get("content", {}).get("parts") or ()
        text_parts: list[str] = []
        tool_calls: list[NormalizedToolCall] = []
        for idx, part in enumerate(parts_out):
            if "text" in part:
                text_parts.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    NormalizedToolCall(
                        id=f"gemini_call_{self.calls}_{idx}",
                        name=str(fc["name"]),
                        arguments=json.dumps(fc.get("args") or {}, allow_nan=False),
                    )
                )
        raw_usage = data.get("usageMetadata") or {}
        usage = {
            "input_tokens": int(raw_usage.get("promptTokenCount") or 0),
            "output_tokens": int(raw_usage.get("candidatesTokenCount") or 0) + int(raw_usage.get("thoughtsTokenCount") or 0),
            "total_tokens": int(raw_usage.get("totalTokenCount") or 0),
        }
        if not usage["total_tokens"]:
            usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        self._accumulate_usage(usage)
        return ProviderResponse(
            content="\n".join(text_parts) if text_parts else None,
            tool_calls=tuple(tool_calls),
            usage=usage,
            http_status=response.status_code,
            usage_complete=(_token_count(raw_usage.get("promptTokenCount"))
                            and _token_count(raw_usage.get("candidatesTokenCount"))),
            provider_model=data.get("modelVersion") or self.model,
        )

    def close(self) -> None:
        self._client.close()


def _strip_additional_properties(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {k: _strip_additional_properties(v) for k, v in schema.items() if k != "additionalProperties"}
    if isinstance(schema, list):
        return [_strip_additional_properties(v) for v in schema]
    return schema


UNIVERSAL_SYSTEM_PROMPT = """You operate a simulated robot arm through visual grounding and physical manipulation skills.
Use exactly one tool call per response. Choose objects, skill types, order, and destinations
strictly from camera observations and the user's instruction.
Normalized coordinates are [0,1] on the primary overhead RGB image: origin top-left, x right, y down;
bbox=[left,top,right,bottom], point=[x,y] inside that box.
Additional auxiliary views (e.g. angled perspective or wrist camera) may be provided to help you judge
3D depth, stacking height, occlusion, and clearances; always specify visual targets on the primary overhead view.
Do not guess hidden object coordinates. After any failed manipulation, inspect the fresh observation and
feedback, then retry or adapt your strategy. Explain each decision concisely in the explanation field.
Call the finishing capability once you judge the task complete; an independent physical evaluator scores the outcome.
"""


class UniversalVisualPolicy(PolicyBase):
    """Provider-agnostic visual grounding policy with multi-camera, push/yaw skills, and hard USD cap."""

    def __init__(
        self,
        settings: Any,
        *,
        frame: Callable[[], RGBDFrame],
        plan: Callable[..., np.ndarray],
        checkpoint: Callable[[], None] = lambda: None,
        emit: Callable[[str, dict], None] = lambda *_: None,
        client: Any | None = None,
        capabilities=None,
        policy_guidance: str | None = None,
        budget_guard: BudgetGuard | None = None,
    ):
        self.settings, self.frame, self.plan = settings, frame, plan
        if capabilities is None or policy_guidance is None:
            from openocto.scenarios import get_scenario

            spec = get_scenario(settings.scenario_id)
            capabilities = spec.capabilities if capabilities is None else capabilities
            policy_guidance = spec.policy_guidance if policy_guidance is None else policy_guidance
        self.capabilities = tuple(capabilities)
        self.policy_guidance = policy_guidance
        self.checkpoint, self.emit = checkpoint, emit
        self.config = PolicyConfig()
        self.provider = resolve_provider(
            getattr(settings, "provider", "auto"),
            settings.model,
            getattr(settings, "api_base_url", None),
        )
        self.budget_guard = budget_guard or BudgetGuard(getattr(settings, "max_usd_budget", None))
        self._owns_client = client is None
        if client is None:
            endpoint = validated_endpoint(self.provider, getattr(settings, "api_base_url", None))
            is_local = self.provider == "openai-compat" and is_loopback_url(endpoint)
            if not settings.allow_paid_api and not is_local:
                raise ConfigError("Paid API execution is disabled; set OPENOCTO_ALLOW_PAID_API=true to authorize")
            api_key = provider_api_key(self.provider, getattr(settings, "api_key_env", None), endpoint=endpoint)
            if not api_key and not is_local:
                env_hint = getattr(settings, "api_key_env", None) or DEFAULT_API_KEY_ENVS.get(self.provider, "OPENAI_API_KEY")
                raise ConfigError(f"{env_hint} is not configured for provider '{self.provider}'")
            client = UniversalModelClient(
                provider=self.provider,
                model=settings.model,
                api_key=api_key,
                api_base_url=getattr(settings, "api_base_url", None),
                max_output_tokens=settings.max_output_tokens,
                timeout_s=settings.api_timeout_seconds,
                reasoning_effort=settings.reasoning_effort,
            )
        # A failed transport can still incur costs; do not retry a capped request.
        if self.budget_guard.max_usd is not None and isinstance(client, UniversalModelClient):
            client.max_retries = 0
        self.client = client
        self.messages: list[dict[str, Any]] = []
        self.calls = self.attempts = self.recovery_actions = 0
        self.successful_responses = 0
        self.inference_seconds = 0.0
        self.no_progress_calls = 0
        self.grounding_attempts = 0
        self.grounding_rejections = 0
        self.grounding_confidences: list[float] = []
        self.pending: tuple[str, str] | None = None
        self._delta = 0

    def bind(self, embodiment_info) -> None:
        self.info = PolicyInfo(
            f"openocto/{self.provider}-visual",
            embodiment_info.action_space,
            embodiment_info.observation_space,
            embodiment_info.control_hz,
            self.settings.model,
        )

    def reset(self, scene) -> None:
        self.messages = [
            {"role": "system", "content": redact_all_secrets(UNIVERSAL_SYSTEM_PROMPT + "\n" + self.policy_guidance)},
            {"role": "user", "content": redact_all_secrets(scene.instruction)},
        ]
        self.calls = self.attempts = self.recovery_actions = self.no_progress_calls = 0
        self.successful_responses = 0
        self.inference_seconds = 0.0
        self.grounding_attempts = self.grounding_rejections = 0
        self.grounding_confidences = []
        self.pending = None
        self._delta = 0

    def _tool_result(self, call_id: str, result: dict[str, Any]) -> None:
        safe = redact_all_secrets(result)
        self.messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(safe, allow_nan=False)})
        self.emit("tool_result", safe)

    def _complete_pending(self, observation: Observation) -> None:
        if self.pending:
            call_id, operation = self.pending
            self._tool_result(call_id, {"operation": operation, **public_observation(observation)})
            self.pending = None

    def _ground_single(self, rgbd: RGBDFrame, raw_target: Any, control_steps: int, role: str = "target") -> tuple[float, float, float]:
        self.grounding_attempts += 1
        try:
            target = VisualTarget.model_validate(raw_target)
            grounded = ground_target(rgbd, target)
            if grounded.confidence < 0.5:
                raise ValueError("Depth confidence is low; observe and select a clear interior surface")
        except Exception:
            self.grounding_rejections += 1
            raise
        self.grounding_confidences.append(float(grounded.confidence))
        cal = rgbd.calibration
        self.emit(
            "visual_grounding",
            {
                "role": role,
                "control_steps": control_steps,
                "target": target.model_dump(mode="json"),
                "measured_depth_metres": grounded.depth,
                "pixel": grounded.pixel,
                "confidence": grounded.confidence,
                "estimated_world_position": grounded.position,
                "camera": {
                    "width": cal.width,
                    "height": cal.height,
                    "fx": cal.fx,
                    "fy": cal.fy,
                    "cx": cal.cx,
                    "cy": cal.cy,
                    "world_from_camera": cal.world_from_camera.tolist(),
                },
            },
        )
        return grounded.position

    def act(self, observation: Observation) -> ActionChunk:
        self.checkpoint()
        self._complete_pending(observation)
        image = observation.images.get("rgb")
        if image is None:
            raise TechnicalAbort("camera_unavailable")
        state = public_observation(observation)
        state["control_step_budget"] = self.settings.control_step_budget
        state["remaining_control_steps"] = max(0, self.settings.control_step_budget - state["control_steps"])
        state["available_cameras"] = sorted(observation.images.keys())
        user_parts: list[dict[str, Any]] = [
            {"type": "text", "text": json.dumps(state, allow_nan=False)},
            {"type": "image_base64", "camera": "rgb", "data": encode_rgb_base64(image)},
        ]
        for cam_name in sorted(observation.images):
            if cam_name != "rgb" and observation.images[cam_name] is not None:
                user_parts.append({"type": "text", "text": f"Auxiliary camera view: {cam_name} (reference only; ground targets on primary overhead rgb)"})
                user_parts.append({"type": "image_base64", "camera": cam_name, "data": encode_rgb_base64(observation.images[cam_name])})
        self.messages.append({"role": "user", "content": user_parts})

        schemas = extended_tool_schemas(self.capabilities)
        while True:
            self.checkpoint()
            self.budget_guard.check_request(self.settings, self.messages, schemas)
            if self.calls >= self.settings.max_model_calls:
                raise TechnicalAbort("model_call_guard: infrastructure limit; no benchmark verdict")
            if self.no_progress_calls >= self.settings.max_no_progress_calls:
                raise TechnicalAbort("no_progress_tool_loop: infrastructure guard; no benchmark verdict")
            self.emit("status", {"state": "waiting_for_model", "provider": self.provider, "model_calls": self.calls, "control_steps": state["control_steps"]})
            start = time.monotonic()
            self.calls += 1
            try:
                response = self.client.complete(self.messages, schemas)
            except TechnicalAbort:
                raise
            except Exception as exc:
                status = getattr(self.client, "last_status", None)
                raise TechnicalAbort(f"{self.provider}_api_error:{type(exc).__name__}:http={status}") from None
            finally:
                self.inference_seconds += time.monotonic() - start
            self.successful_responses += 1

            turn_est = estimate_cost_usd(
                self.settings.model,
                response.usage,
                input_price_per_million=getattr(self.settings, "input_price_per_million", None),
                output_price_per_million=getattr(self.settings, "output_price_per_million", None),
            )
            turn_cost = response.reported_cost_usd if response.reported_cost_usd is not None else turn_est.get("estimated_cost_usd")
            if response.reported_cost_usd is None and (
                not getattr(response, "usage_complete", True) or not response.usage.get("input_tokens")
                or not _token_count(response.usage.get("output_tokens"))
            ):
                turn_cost = None
            self.budget_guard.record(turn_cost)
            self.checkpoint()

            self.messages.append(
                redact_all_secrets(
                    {
                        "role": "assistant",
                        "content": response.content,
                        "tool_calls": [
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                            for tc in response.tool_calls
                        ],
                    }
                )
            )
            self.emit(
                "model_response",
                {
                    "provider": self.provider,
                    "content": redact_all_secrets(response.content),
                    "model_calls": self.calls,
                    "inference_seconds": self.inference_seconds,
                    "turn_usage": response.usage,
                    "estimated_spent_usd": round(self.budget_guard.spent_usd, 6),
                },
            )

            if len(response.tool_calls) != 1:
                for tc in response.tool_calls:
                    self._tool_result(tc.id, {"error": "Use exactly one tool per response; no requested operation executed"})
                if not response.tool_calls:
                    self.messages.append({"role": "user", "content": "Use exactly one tool call to act, observe, or finish."})
                self.no_progress_calls += 1
                continue

            call = response.tool_calls[0]
            try:
                args = json.loads(call.arguments)
                if not isinstance(args, dict) or not isinstance(args.get("explanation"), str) or len(args["explanation"]) > 500:
                    raise ValueError("Provide a concise explanation string (maximum 500 characters)")
                capability = resolve_capability(self.capabilities, call.name)
                operation = capability.operation
                rgbd = self.frame() if (capability.requires_target or operation == "push") else None
                if operation == "push":
                    if set(args) != {"explanation", "start_target", "end_target"}:
                        raise ValueError("push requires explanation, start_target, and end_target")
                    start_pos = self._ground_single(rgbd, args["start_target"], state["control_steps"], role="push_start")
                    end_pos = self._ground_single(rgbd, args["end_target"], state["control_steps"], role="push_end")
                    controls = validate_plan(self.plan(operation, (start_pos, end_pos)), self.info.action_space)
                else:
                    allowed = {"explanation", "target"} if capability.requires_target else {"explanation"}
                    if getattr(capability, "supports_yaw", False):
                        allowed = allowed | {"yaw_deg"}
                    if not set(args).issubset(allowed) or (capability.requires_target and "target" not in args):
                        raise ValueError("Unexpected or missing tool arguments")
                    position = None
                    if capability.requires_target:
                        position = self._ground_single(rgbd, args["target"], state["control_steps"], role="target")
                    if "yaw_deg" in args:
                        controls = validate_plan(self.plan(operation, position, yaw_deg=float(args["yaw_deg"])), self.info.action_space)
                    else:
                        controls = validate_plan(self.plan(operation, position), self.info.action_space)
            except TechnicalAbort:
                raise
            except (ValueError, KeyError, TypeError) as exc:
                self._tool_result(call.id, {"error": redact_all_secrets(str(exc))})
                self.no_progress_calls += 1
                continue

            self.emit("tool_call", {"provider": self.provider, "operation": operation, "arguments": redact_all_secrets(args), "planned_control_steps": len(controls)})
            if capability.manipulation:
                self.attempts += 1
                if state["feedback"].get("code") in {"failed", "grasp_failed", "empty_gripper", "unreachable", "position_not_reached"}:
                    self.recovery_actions += 1
                self.no_progress_calls = 0
            else:
                self.no_progress_calls += 1

            actions = [
                Action(
                    row,
                    {
                        "operation": operation,
                        "skill_end": i == len(controls) - 1,
                        **({"openocto_finish": True} if capability.terminal and i == len(controls) - 1 else {}),
                    },
                )
                for i, row in enumerate(controls)
            ]
            self.pending = (call.id, operation)
            self.emit("status", {"state": "executing", "provider": self.provider, "model_calls": self.calls, "manipulation_attempts": self.attempts})
            return ActionChunk(actions, control_hz=self.info.control_hz, inference_latency_s=time.monotonic() - start)

    def cost_summary(self) -> dict[str, Any]:
        usage = dict(getattr(self.client, "usage", {}) or {})
        est = estimate_cost_usd(
            self.settings.model,
            usage,
            input_price_per_million=getattr(self.settings, "input_price_per_million", None),
            output_price_per_million=getattr(self.settings, "output_price_per_million", None),
        )
        reported = (
            round(self.client.reported_cost_usd, 8)
            if getattr(self.client, "has_reported_cost", False)
            else None
        )
        return {
            "provider": self.provider,
            "token_usage": usage or None,
            "api_cost_usd": reported,
            "estimated_cost_usd": est.get("estimated_cost_usd"),
            "pricing_table_version": PRICING_TABLE_VERSION,
            "cost_basis": "provider_reported" if reported is not None else est.get("basis"),
            "budget_spent_usd": self.budget_guard.spent_usd,
            "budget_halted": self.budget_guard.halted_reason,
            "cost_unverified": (self.budget_guard.unmetered
                                or getattr(self.client, "calls", self.calls) > self.successful_responses),
            "grounding_stats": {
                "attempts": self.grounding_attempts,
                "rejections": self.grounding_rejections,
                "mean_confidence": round(float(np.mean(self.grounding_confidences)), 4) if self.grounding_confidences else None,
            },
        }

    def on_trial_end(self, record, log_dir, run_id) -> None:
        if record.steps:
            self._complete_pending(record.steps[-1].result.observation)
        summary = self.cost_summary()
        record.metadata.update(
            {
                "provider": self.provider,
                "model_calls": getattr(self.client, "calls", self.calls),
                "policy_turns": self.calls,
                "successful_model_responses": self.successful_responses,
                "manipulation_attempts": self.attempts,
                "recovery_actions": self.recovery_actions,
                "inference_seconds": self.inference_seconds,
                "gpt_inference_seconds": self.inference_seconds if self.provider in ("openai", "openai-chat") else 0.0,
                **summary,
            }
        )
        record.policy_transcript = self.transcript()

    def transcript(self) -> list[dict[str, Any]]:
        result = copy.deepcopy(self.messages)
        for msg in result:
            if isinstance(msg.get("content"), list):
                msg["content"] = [
                    part
                    if part.get("type") == "text"
                    else {"type": "image_reference", "camera": part.get("camera", "rgb"), "note": "actual camera frame stored in experiment artifacts"}
                    for part in msg["content"]
                ]
        return redact_all_secrets(result)

    def transcript_delta(self) -> list[dict[str, Any]]:
        result = self.transcript()[self._delta:]
        self._delta = len(self.messages)
        return result

    def close(self) -> None:
        if self._owns_client:
            self.client.close()
