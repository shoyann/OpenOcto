param(
    [int]$Port = 8765,
    [string]$Scenario = "lab001"
)
$ErrorActionPreference = "Stop"
$env:RERUN_ANALYTICS_ENABLED = "false"
Write-Host "Launching OpenOcto Arena at http://127.0.0.1:$Port (scenario: $Scenario)" -ForegroundColor Cyan
uv run --frozen openocto serve --host 127.0.0.1 --port $Port --scenario $Scenario
