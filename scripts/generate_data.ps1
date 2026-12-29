$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = Join-Path $root "src"

Write-Host "[1/3] Generating synthetic dataset ..." -ForegroundColor Cyan
& $py -m qwen_video_decision.generate_data --config configs/data.yaml

Write-Host "[2/3] Validating, splitting and reporting ..." -ForegroundColor Cyan
& $py -m qwen_video_decision.validate_data --config configs/data.yaml

Write-Host "[3/3] Done. See reports/data_report.md and data/splits/." -ForegroundColor Green
