$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
& (Join-Path $project 'g1_presentation\G1.ps1') -Interface sim -Action Rehearse
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Start-Process 'http://127.0.0.1:8774/'
