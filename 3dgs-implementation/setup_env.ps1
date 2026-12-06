# Creates the project's Python environment in .venv and installs everything.
# Run from the project folder:   powershell -ExecutionPolicy Bypass -File setup_env.ps1
#
# Why these exact versions:
#   gsplat (the fast CUDA renderer we use from Phase 4) only publishes a
#   ready-built Windows package for Python 3.10 + PyTorch 2.4 + CUDA 12.4.
#   Using that combination means no CUDA Toolkit / Visual Studio install.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$gsplatWheel = "https://github.com/nerfstudio-project/gsplat/releases/download/v1.5.3/gsplat-1.5.3%2Bpt24cu124-cp310-cp310-win_amd64.whl"

if (-not (Test-Path .venv)) {
    uv venv .venv --python 3.10
}

# 1. PyTorch (and torchvision, which open_clip needs) built for CUDA 12.4 (~2.5 GB).
#    Installed first so step 3 does not pull a newer CPU-only torch.
uv pip install --python .venv torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124

# 2. gsplat, prebuilt for that exact torch/CUDA/Python combo
uv pip install --python .venv $gsplatWheel

# 3. Everything else from PyPI
uv pip install --python .venv -r requirements.txt

Write-Host "`nDone. Check it with:  .venv\Scripts\python scripts\00_check_env.py"
