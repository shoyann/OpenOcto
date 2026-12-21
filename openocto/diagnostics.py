"""Read-only host diagnostics. Only an explicit whitelist of environment is read."""
from __future__ import annotations

import ctypes.util
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess


def command(args: list[str]) -> dict:
    try:
        run = subprocess.run(args, capture_output=True, text=True, timeout=20, check=False)
        return {"available": True, "returncode": run.returncode, "stdout": run.stdout.strip(), "stderr": run.stderr.strip()}
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": type(exc).__name__}


def diagnose() -> dict:
    mem = {}
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable", "SwapTotal"):
                mem[key + "_KiB"] = int(value.split()[0])
    else:
        try:
            import psutil
            vm = psutil.virtual_memory()
            mem = {"MemTotal_KiB": int(vm.total // 1024), "MemAvailable_KiB": int(vm.available // 1024)}
        except ImportError:
            pass
    packages = {}
    for name in ("openocto", "inspect-robots", "inspect-robots-agent", "mujoco", "mink", "numpy", "scipy", "pydantic", "httpx", "imageio", "imageio-ffmpeg", "fastapi", "uvicorn"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    disk = shutil.disk_usage(Path.cwd())
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "os_release": platform.freedesktop_os_release() if platform.system() == "Linux" else {},
        "python": platform.python_version(), "cpu": command(["lscpu"]),
        "memory": mem, "disk": {"total_bytes": disk.total, "free_bytes": disk.free},
        "nvidia": command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "graphics": {"DISPLAY": os.getenv("DISPLAY"), "WAYLAND_DISPLAY": os.getenv("WAYLAND_DISPLAY"), "MUJOCO_GL": os.getenv("MUJOCO_GL"),
            "egl_library": ctypes.util.find_library("EGL"), "gl_library": ctypes.util.find_library("GL"), "vulkan_library": ctypes.util.find_library("vulkan"),
            "vulkaninfo": command(["vulkaninfo", "--summary"])},
        "packages": packages, "api_key_present": bool(os.getenv("OPENAI_API_KEY")),
        "active_backend": "mujoco",
        "isaac_decision": "Not installed: this development host has approximately 12 GiB VRAM and 15 GiB WSL RAM, below the official 16 GB VRAM / 32 GB RAM requirements. Re-evaluate on a different host.",
    }


def write_diagnostics(path: Path | None = None) -> dict:
    result = diagnose()
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
