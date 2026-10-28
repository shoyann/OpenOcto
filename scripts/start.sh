#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$HOME/.local/bin:$PATH"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export RERUN_ANALYTICS_ENABLED=false
exec uv run --frozen openocto serve --host 127.0.0.1 --port 8765 "$@"
