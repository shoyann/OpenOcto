"""Public-only external operator console. Never reads simulator files or scores.

The external model chooses every visual target. This script performs no image
analysis, object classification, planning or hidden-state lookup.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8765"
DESTINATION = Path(os.environ.get("OPENOCTO_OPERATOR_DIR", str(Path.home() / ".cache" / "openocto" / "operator"))).expanduser().resolve()
INSTRUCTION = "Identify the red and blue sample vials and place each into the tray matching its color."
PROHIBITED = {"success", "privileged_evaluation", "evaluation", "objects", "object_positions", "ground_truth", "reward", "identity", "matching_tray", "correct_mapping"}


def call(path: str, payload: dict | None = None):
    if not path.startswith("/api/"):
        raise ValueError("Only the local public bridge API is allowed")
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=10) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Bridge HTTP {exc.code}; request rejected") from None


def assert_public(value):
    if isinstance(value, dict):
        if PROHIBITED.intersection(value):
            raise RuntimeError("Public bridge rejected prohibited evaluator fields")
        for nested in value.values():
            assert_public(nested)
    elif isinstance(value, list):
        for nested in value:
            assert_public(nested)


def observe(wait: float):
    deadline = time.monotonic() + min(wait, 50)
    while True:
        snapshot = call("/api/observation")
        assert_public(snapshot)
        if snapshot.get("awaiting_decision") or not snapshot.get("active", True) or time.monotonic() >= deadline:
            break
        time.sleep(.25)
    frame_url = snapshot.get("frame_url")
    if frame_url and snapshot.get("request_id") and snapshot.get("awaiting_decision"):
        if not frame_url.startswith("/api/"):
            raise ValueError("Unexpected frame URL")
        DESTINATION.mkdir(parents=True, exist_ok=True)
        file = DESTINATION / f"frame-{snapshot['request_id']}.png"
        with urlopen(BASE + frame_url, timeout=10) as response:
            file.write_bytes(response.read())
        snapshot["local_frame"] = str(file)
        distro = os.environ.get("WSL_DISTRO_NAME")
        if distro:
            snapshot["windows_frame"] = "\\\\wsl.localhost\\" + distro + str(file).replace("/", "\\")
        (DESTINATION / f"observation-{snapshot['request_id']}.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(json.dumps(snapshot, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start")
    start.add_argument("--seed", type=int, required=True)
    start.add_argument("--operator-model", help="Declared external operator model; omitted when unspecified")
    start.add_argument("--wait", type=float, default=20)
    observation = sub.add_parser("observe")
    observation.add_argument("--wait", type=float, default=20)
    action = sub.add_parser("act")
    action.add_argument("--request-id", required=True)
    action.add_argument("--operation", choices=["pick", "place", "observe", "status", "finish"], required=True)
    action.add_argument("--bbox", nargs=4, type=float)
    action.add_argument("--point", nargs=2, type=float)
    action.add_argument("--explanation", required=True)
    action.add_argument("--wait", type=float, default=30)
    args = parser.parse_args()
    if args.command == "start":
        payload = {"mode": "assistant", "seed": args.seed, "instruction": INSTRUCTION, "viewer": False}
        if args.operator_model:
            payload["external_operator_model"] = args.operator_model
        call("/api/start", payload)
    elif args.command == "act":
        payload = {"request_id": args.request_id, "operation": args.operation, "explanation": args.explanation}
        if args.operation in {"pick", "place"}:
            if args.bbox is None or args.point is None:
                parser.error("pick/place require an explicit model-chosen bbox and point")
            payload["target"] = {"bbox": args.bbox, "point": args.point}
        call("/api/action", payload)
    observe(args.wait)


if __name__ == "__main__":
    main()
