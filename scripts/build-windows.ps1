# Builds the small NoteTaker installer (about 30 MB): the desktop app, uv, the AI service package and the
# exact dependency lists. The AI engine itself (Python + libraries) is installed by the app on first launch.
# Needs: Node 20+, Rust (MSVC) and uv (https://docs.astral.sh/uv/). GitHub Actions runs the same steps.
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent

& "$PSScriptRoot\prepare-bundle.ps1"

Push-Location "$root\apps\desktop"
try {
    npm ci
    npx tauri build --bundles nsis
} finally { Pop-Location }

Write-Host "Installer: apps\desktop\src-tauri\target\release\bundle\nsis\" -ForegroundColor Green
