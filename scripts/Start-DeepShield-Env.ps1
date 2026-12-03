param([ValidateRange(1024,65535)][int]$Port = 8000)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $projectRoot '.env'
if (-not (Test-Path -LiteralPath $envFile)) {
    Copy-Item -LiteralPath (Join-Path $projectRoot '.env.example') -Destination $envFile
    throw 'Created .env. Open it, replace YOUR_OPENAI_API_KEY_HERE with your key, save, and run again. Do not share this file.'
}
$values = @{}
foreach ($line in Get-Content -LiteralPath $envFile -Encoding UTF8) {
    $entry = $line.Trim()
    if (-not $entry -or $entry.StartsWith('#')) { continue }
    $parts = $entry.Split([char[]]'=', 2)
    if ($parts.Count -ne 2) { throw 'Invalid .env line. Use NAME=value.' }
    $name = $parts[0].Trim()
    if ($name -notin @('OPENAI_API_KEY', 'OPENAI_MODEL')) { throw 'Only OPENAI_API_KEY and OPENAI_MODEL are supported in .env.' }
    $value = $parts[1].Trim()
    if ($value.Length -ge 2 -and (($value.StartsWith('"') -and $value.EndsWith('"')) -or ($value.StartsWith("'") -and $value.EndsWith("'")))) {
        $value = $value.Substring(1, $value.Length - 2)
    }
    $values[$name] = $value
}
if (-not $values['OPENAI_API_KEY'] -or $values['OPENAI_API_KEY'] -eq 'YOUR_OPENAI_API_KEY_HERE') {
    throw 'Enter your API key in .env first. Never paste the key in chat or frontend code.'
}
$env:OPENAI_API_KEY = $values['OPENAI_API_KEY']
if ($values['OPENAI_MODEL']) { $env:OPENAI_MODEL = $values['OPENAI_MODEL'] }
& (Join-Path $PSScriptRoot 'Start-DeepShield.ps1') -Port $Port
