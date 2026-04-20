$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPath = Join-Path $root ".venv-cpu"

python -m venv $venvPath
& (Join-Path $venvPath "Scripts\Activate.ps1")
python -m pip install --upgrade pip
pip install torch==1.13.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r (Join-Path $root "requirements-cpu.txt")

Write-Host "CPU environment is ready at $venvPath"
