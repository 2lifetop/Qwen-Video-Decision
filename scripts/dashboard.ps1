$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = Join-Path $root "src"

Write-Host "Starting training dashboard at http://127.0.0.1:8765/ ..." -ForegroundColor Cyan
& $py -m qwen_video_decision.dashboard --open
