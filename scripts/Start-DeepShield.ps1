$ErrorActionPreference = 'Stop'
if (-not $env:DEEPSHIELD_VIDEO_MODEL) { $env:DEEPSHIELD_VIDEO_MODEL = 'regional' }
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (-not $env:DEEPSHIELD_FFMPEG) {
    $localFfmpeg = 'D:\Temp\DeepShieldFaceFusion\runtime\Library\bin\ffmpeg.exe'
    if (Test-Path -LiteralPath $localFfmpeg) { $env:DEEPSHIELD_FFMPEG = $localFfmpeg }
}
if (!(Test-Path 'frontend/dist/index.html')) {
    throw 'Build giao dien truoc: cd frontend; npm ci; npm run build'
}
Write-Host 'DeepShieldAI: http://127.0.0.1:8000 — Ctrl+C de dung.'
& '.\.venv\Scripts\python.exe' -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --no-access-log
