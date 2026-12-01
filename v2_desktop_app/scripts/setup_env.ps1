# Creates RAVAN_PC\.venv and installs everything the project needs. Nothing outside this folder is modified.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1            # runtime packages
#   powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Dev       # + pytest / mypy / ruff / reportlab
#
# Why a venv: the system-wide PyTorch on many machines is a CPU build or a CUDA build without kernels for RTX 50-series
# (Blackwell, compute capability 12.0). Those need the CUDA 12.8 build. The venv keeps this isolated.
param([switch]$Dev)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "Creating virtual environment (needs Python 3.10-3.12 on PATH)..."
    python -m venv (Join-Path $root ".venv")
}
& $py -m pip install --upgrade pip
Write-Host "Installing runtime requirements (PyTorch CUDA 12.8 is ~2.9 GB; pip resumes poorly - on a slow link use curl, see README)..."
& $py -m pip install -r (Join-Path $root "requirements.txt") --default-timeout 60 --retries 10
if ($Dev) {
    & $py -m pip install -r (Join-Path $root "requirements-dev.txt")
}
Write-Host ""
Write-Host "Verifying CUDA with a REAL kernel launch..."
& $py (Join-Path $root "main.py") --check
