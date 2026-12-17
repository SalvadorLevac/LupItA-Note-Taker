# Prepares what the installer carries next to the desktop app (run from the repository root):
#   apps/desktop/src-tauri/bin/uv.exe                     package manager used by the first-run setup
#   apps/desktop/src-tauri/ai-service/*.whl               the NoteTaker AI service
#   apps/desktop/src-tauri/ai-service/runtime/*.lock      exact Windows dependency versions (cpu, cuda)
# Needs uv on PATH (https://docs.astral.sh/uv/). Used by .github/workflows/windows.yml.
param([string]$UvVersion = "0.11.32")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$tauri = Join-Path $root "apps\desktop\src-tauri"
$bin = Join-Path $tauri "bin"
$svc = Join-Path $tauri "ai-service"
$rt = Join-Path $svc "runtime"
foreach ($d in @($bin, $svc)) { if (Test-Path $d) { Remove-Item $d -Recurse -Force } }
New-Item -ItemType Directory -Force -Path $bin, $rt | Out-Null

Write-Host "1/3 Downloading uv $UvVersion for the installer"
$zip = Join-Path $env:TEMP "uv-$UvVersion.zip"
Invoke-WebRequest "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
Expand-Archive $zip -DestinationPath (Join-Path $env:TEMP "uv-$UvVersion") -Force
Copy-Item (Join-Path $env:TEMP "uv-$UvVersion\uv.exe") $bin

Write-Host "2/3 Building the AI service package"
uv build --wheel (Join-Path $root "services\ai") --out-dir $svc
if ($LASTEXITCODE -ne 0) { throw "wheel build failed" }

Write-Host "3/3 Locking exact Windows dependency versions"
$src = Join-Path $root "services\ai\runtime"
Copy-Item (Join-Path $src "*.in") $rt
Push-Location $rt
uv pip compile requirements.in --python-version 3.11 --python-platform x86_64-pc-windows-msvc --torch-backend cpu --no-header -o requirements-cpu.lock
if ($LASTEXITCODE -ne 0) { throw "cpu lock failed" }
uv pip compile requirements-cuda.in --python-version 3.11 --python-platform x86_64-pc-windows-msvc --torch-backend cu126 --no-header -o requirements-cuda.lock
if ($LASTEXITCODE -ne 0) { throw "cuda lock failed" }
Pop-Location
Select-String -Path (Join-Path $rt "*.lock") -Pattern "^(torch|faster-whisper|pyannote-audio|ctranslate2|numpy)==" | ForEach-Object { $_.Line }
Write-Host "Bundle ready in $tauri"
