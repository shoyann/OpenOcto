#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo 'Install uv in your user account first: https://docs.astral.sh/uv/getting-started/installation/' >&2
  exit 1
fi
uv sync --frozen --python 3.11
uv run --frozen openocto doctor --output evidence/local-hardware.json
echo 'Setup complete. Run: bash scripts/start.sh'
