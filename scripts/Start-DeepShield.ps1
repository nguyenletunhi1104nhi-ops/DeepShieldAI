param(
    [ValidateRange(1024,65535)][int]$Port = 8000,
    [switch]$EnableOpenAI
)
$ErrorActionPreference = 'Stop'
if ($EnableOpenAI -and -not $env:OPENAI_API_KEY) {
    $deepShieldSecureKey = Read-Host 'Nhap OpenAI API key (duoc che, khong luu vao file)' -AsSecureString
    $env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $deepShieldSecureKey).Password
    Remove-Variable deepShieldSecureKey
    if (-not $env:OPENAI_API_KEY) { throw 'Chua nhap API key.' }
}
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
Write-Host "DeepShieldAI: http://127.0.0.1:$Port - Ctrl+C de dung."
Write-Host 'OpenAI chi duoc goi khi ban dong y va bam nut giai thich tren web.'
& '.\.venv\Scripts\python.exe' -m uvicorn backend.app.main:app --host 127.0.0.1 --port $Port --no-access-log
