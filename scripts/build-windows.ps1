# Builds the NoteTaker Windows installer (NSIS .exe and .msi).
# Run from the repository root in PowerShell:  .\scripts\build-windows.ps1
# Add -CloudOnly to skip the local AI models (much smaller installer; needs API keys).
param([switch]$CloudOnly)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

Write-Host "1/3  Python service environment" -ForegroundColor Cyan
Push-Location "$root\services\ai"
if (-not (Test-Path .venv)) { py -3.11 -m venv .venv }
.\.venv\Scripts\python -m pip install --upgrade pip
$extras = if ($CloudOnly) { "windows" } else { "windows,local-ai" }
.\.venv\Scripts\python -m pip install -e ".[$extras]" pyinstaller

Write-Host "2/3  Freezing the service with PyInstaller (folder build, fast start-up)" -ForegroundColor Cyan
$collect = @("--collect-all", "uvicorn", "--collect-all", "reportlab", "--collect-all", "docx",
             "--collect-data", "notetaker_ai")  # built-in summary templates
if (-not $CloudOnly) { $collect += @("--collect-all", "faster_whisper", "--collect-all", "ctranslate2",
                                      "--collect-all", "pyannote", "--collect-all", "lightning_fabric",
                                      "--collect-all", "speechbrain", "--collect-all", "torchaudio") }
.\.venv\Scripts\pyinstaller run_service.py --name notetaker-ai --noconfirm --clean --console @collect
Pop-Location

Write-Host "3/3  Building the desktop app and installer" -ForegroundColor Cyan
Push-Location "$root\apps\desktop"
npm ci
npx tauri build
Pop-Location
Write-Host "Done. Installers are in apps\desktop\src-tauri\target\release\bundle\" -ForegroundColor Green
