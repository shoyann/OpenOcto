"""Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for OpenOcto.

Allows any MCP-enabled AI coding or multimodal agent (Claude, Gemini, Codex,
Cursor, Antigravity) to connect directly to an OpenOcto loopback workbench,
receive real RGB camera frames as native MCP image content blocks, and execute
visually grounded robot actions under strict information-boundary enforcement.
"""
from __future__ import annotations

import base64
import json
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from openocto.scenarios import list_scenarios
from openocto.scenarios.suites import list_suites

PROTOCOL_VERSION = "2024-11-05"
PROHIBITED_BRIDGE_KEYS = frozenset(
    {"success", "privileged_evaluation", "evaluation", "objects", "object_positions", "ground_truth", "reward", "identity"}
)


def _assert_public_payload(value: Any) -> None:
    if isinstance(value, dict):
        if PROHIBITED_BRIDGE_KEYS.intersection(value):
            raise RuntimeError("MCP bridge rejected prohibited evaluator fields")
        for v in value.values():
            _assert_public_payload(v)
    elif isinstance(value, list):
        for item in value:
            _assert_public_payload(item)


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "openocto_list_scenarios",
        "description": "List all registered OpenOcto physical robotics scenarios and official benchmark suites.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "openocto_start_trial",
        "description": "Start a new audited robot arm trial in assistant mode on the local OpenOcto server and return the initial camera observation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "scenario_id": {"type": "string", "description": "Scenario ID such as lab001..lab008"},
                "seed": {"type": "integer", "description": "Optional layout seed (defaults to scenario's first official seed)"},
                "operator_model": {"type": "string", "description": "Declared operator model label (provenance only)"},
                "perturbation_profile": {"type": "string", "description": "Optional perturbation profile: nominal, lighting_shift, physics_drift, camera_jitter, stress_test"},
            },
            "required": ["scenario_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "openocto_get_observation",
        "description": "Read the current public robot state, capabilities, feedback, request_id, and live PNG camera frame.",
        "inputSchema": {
            "type": "object",
            "properties": {"wait_seconds": {"type": "number", "default": 15.0}},
            "additionalProperties": False,
        },
    },
    {
        "name": "openocto_execute_action",
        "description": "Submit one visually grounded robot action (pick, place, push, observe, status, finish) tied to the current request_id, wait for physical execution, and return the next observation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "request_id": {"type": "string"},
                "operation": {"type": "string"},
                "explanation": {"type": "string", "maxLength": 500},
                "target": {
                    "type": "object",
                    "properties": {
                        "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                        "point": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                    },
                    "required": ["bbox", "point"],
                },
                "wait_seconds": {"type": "number", "default": 25.0},
            },
            "required": ["request_id", "operation", "explanation"],
            "additionalProperties": False,
        },
    },
    {
        "name": "openocto_get_leaderboard",
        "description": "Fetch the verified multi-model benchmark leaderboard from the local OpenOcto Arena server.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


class OpenOctoMCPServer:
    """Stateless JSON-RPC 2.0 handler bridging MCP tool calls to OpenOcto's loopback API."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765"):
        if not base_url.startswith(("http://127.0.0.1:", "http://localhost:")):
            raise ValueError("OpenOcto MCP server connects only to loopback workbench URLs")
        self.base_url = base_url.rstrip("/")

    def _http_json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = Request(self.base_url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"OpenOcto HTTP {exc.code}: {detail}") from None
        except URLError as exc:
            raise RuntimeError(f"Cannot connect to local OpenOcto server at {self.base_url}: {exc.reason}") from None

    def _http_bytes(self, path: str) -> bytes:
        req = Request(self.base_url + path)
        with urlopen(req, timeout=15) as resp:
            return resp.read()

    def _observe_content(self, wait_seconds: float = 15.0) -> list[dict[str, Any]]:
        deadline = time.monotonic() + min(max(wait_seconds, 0.5), 45.0)
        snapshot: dict[str, Any] = {}
        while True:
            snapshot = self._http_json("/api/observation")
            _assert_public_payload(snapshot)
            if snapshot.get("awaiting_decision") or not snapshot.get("active", True) or time.monotonic() >= deadline:
                break
            time.sleep(0.25)
        content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(snapshot, indent=2)}]
        frame_url = snapshot.get("frame_url")
        if frame_url and snapshot.get("request_id") and snapshot.get("awaiting_decision"):
            png = self._http_bytes(frame_url)
            content.append(
                {
                    "type": "image",
                    "data": base64.b64encode(png).decode("ascii"),
                    "mimeType": "image/png",
                }
            )
        return content

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "openocto_list_scenarios":
            payload = {
                "scenarios": [s.public_dict() for s in list_scenarios()],
                "suites": list_suites(),
            }
            return {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}
        if name == "openocto_start_trial":
            body: dict[str, Any] = {
                "mode": "assistant",
                "scenario_id": arguments["scenario_id"],
                "viewer": False,
            }
            if arguments.get("seed") is not None:
                body["seed"] = int(arguments["seed"])
            if arguments.get("operator_model"):
                body["external_operator_model"] = str(arguments["operator_model"])
            if arguments.get("perturbation_profile"):
                body["perturbation_profile"] = str(arguments["perturbation_profile"])
            self._http_json("/api/start", body)
            return {"content": self._observe_content(20.0)}
        if name == "openocto_get_observation":
            return {"content": self._observe_content(float(arguments.get("wait_seconds", 15.0)))}
        if name == "openocto_execute_action":
            body = {
                "request_id": arguments["request_id"],
                "operation": arguments["operation"],
                "explanation": arguments["explanation"],
            }
            if arguments.get("target") is not None:
                body["target"] = arguments["target"]
            self._http_json("/api/action", body)
            return {"content": self._observe_content(float(arguments.get("wait_seconds", 25.0)))}
        if name == "openocto_get_leaderboard":
            board = self._http_json("/api/leaderboard")
            return {"content": [{"type": "text", "text": json.dumps(board, indent=2)}]}
        raise ValueError(f"Unknown MCP tool: {name}")

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}
        if method == "notifications/initialized":
            return None
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "openocto-mcp", "version": "1.0.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": MCP_TOOLS}
            elif method == "tools/call":
                result = self.call_tool(str(params.get("name", "")), dict(params.get("arguments") or {}))
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}


def serve_stdio(port: int = 8765) -> int:
    server = OpenOctoMCPServer(f"http://127.0.0.1:{port}")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        resp = server.handle_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0
