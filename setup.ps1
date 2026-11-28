# Windows setup. Run from the repo folder in PowerShell:
#   Set-ExecutionPolicy -Scope Process Bypass; .\setup.ps1
# Needs Python 3.11 installed (python.org or `winget install Python.Python.3.11`).

$ErrorActionPreference = "Stop"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# CPU-only PyTorch keeps the download small on a laptop. On a CUDA machine, drop the index URL.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
python -m pytest -q

Write-Host ""
Write-Host "Next:"
Write-Host "  1. Install Ollama from https://ollama.com, then:  ollama pull qwen2.5:3b"
Write-Host "  2. python app\app.py --set rerank.enabled=false      (demo on the sample contract)"
Write-Host "  3. python data\download_legalbenchrag.py             (real CUAD contracts)"
