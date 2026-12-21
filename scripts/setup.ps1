$ErrorActionPreference = "Stop"
Write-Host "Setting up OpenOcto Arena on Windows..." -ForegroundColor Cyan
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv is required. Install from https://docs.astral.sh/uv/getting-started/installation/"
}
uv sync --frozen --python 3.12
Write-Host "Running environment diagnostics..." -ForegroundColor Cyan
uv run --frozen openocto doctor
Write-Host "Setup complete. Launch the Arena dashboard with: .\scripts\start.ps1" -ForegroundColor Green
