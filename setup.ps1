# Windows setup. Run from the repo folder in PowerShell:
#   Set-ExecutionPolicy -Scope Process Bypass; .\setup.ps1
# Needs Python 3.11 (or 3.12):  winget install Python.Python.3.11   then open a NEW PowerShell window.

$ErrorActionPreference = "Stop"

function Check($what) {
    if ($LASTEXITCODE -ne 0) { Write-Host "`nFAILED: $what" -ForegroundColor Red; exit 1 }
}

# Find Python 3.11 or 3.12 through the py launcher.
$pyver = $null
foreach ($v in "3.11", "3.12") {
    try { & py "-$v" --version *> $null; if ($LASTEXITCODE -eq 0) { $pyver = $v; break } } catch { }
}
if (-not $pyver) {
    Write-Host "Python 3.11 was not found on this computer." -ForegroundColor Yellow
    Write-Host "Install it with:   winget install Python.Python.3.11"
    Write-Host "(or download it from https://www.python.org/downloads/release/python-3119/ and tick 'Add python.exe to PATH')"
    Write-Host "Then CLOSE this PowerShell window, open a new one, and run .\setup.ps1 again."
    exit 1
}
Write-Host "Using Python $pyver"

if (-not (Test-Path .venv)) { & py "-$pyver" -m venv .venv; Check "creating the virtual environment" }
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip;                                      Check "upgrading pip"
# CPU-only PyTorch keeps the download small on a laptop. On a CUDA machine, drop the index URL.
pip install torch --index-url https://download.pytorch.org/whl/cpu;       Check "installing torch"
pip install -r requirements.txt;                                          Check "installing requirements"
pip install -e .;                                                         Check "installing the project"
python -m pytest -q;                                                      Check "running tests"

Write-Host ""
Write-Host "Setup complete. Next:" -ForegroundColor Green
Write-Host "  1. Install Ollama from https://ollama.com, then:  ollama pull qwen2.5:1.5b   (or use the free cloud model: copy .env.example to .env and add a Groq key)"
Write-Host "  2. python app\app.py                                  (demo on the sample contracts)"
Write-Host "  3. python data\download_legalbenchrag.py             (real CUAD contracts)"
Write-Host "Each new PowerShell window: run  .\.venv\Scripts\Activate.ps1  first."
