$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$env:PYTHONPATH = Join-Path $root "src"

Write-Host "Starting LoRA SFT (Qwen2.5-VL-3B) ..." -ForegroundColor Cyan
& $py -m qwen_video_decision.train --train-config configs/train.yaml --data-config configs/data.yaml
