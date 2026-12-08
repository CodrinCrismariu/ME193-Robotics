param(
    [string]$Interface = 'sim',
    [ValidateSet('Start','Observe','Describe','Status','Arm','Disarm','Stop','Rehearse')][string]$Action = 'Start',
    [string]$EchoWorker
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'
$output = Join-Path $project 'runs\professor-action\presentation-rehearsal'
$observer = 'http://127.0.0.1:8774/rehearsal/status'
function Get-Instructor {
    try { Invoke-RestMethod -Uri $observer -TimeoutSec 3 }
    catch { return $null }
}
Push-Location -LiteralPath $project
try {
    if ($Action -eq 'Rehearse') {
        if ($Interface -ne 'sim') { throw 'Rehearsal requires the sim interface.' }
        & $python -B -m professor_action.g1_session prepare-rehearsal --interface sim | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'Could not prepare the loopback rehearsal.' }
    } elseif ($Action -notin @('Start','Observe')) {
        & $python -B -m professor_action.g1_session ($Action.ToLowerInvariant()) --interface $Interface
        exit $LASTEXITCODE
    }
    $binding = & $python -B -m professor_action.g1_session describe --interface $Interface
    if ($LASTEXITCODE -ne 0) { throw 'Could not resolve the requested interface.' }
    $link = ($binding -join "`n" | ConvertFrom-Json).interface
    if ($Action -eq 'Observe' -and $link.endpoint -ne 'G1') { throw 'Observe requires a physical Ethernet interface.' }
    if (-not $link.connected -or -not $link.address) { throw "$Interface has no connected IPv4 link." }
    $existing = Get-Instructor
    if ($existing -and $existing.interface.name -ne $link.name) {
        throw 'Another instructor is running. Stop that session before changing interfaces.'
    }
    if ($existing -and $Action -eq 'Observe' -and -not $existing.output.receive_only) {
        throw 'Another session has a command publisher. Stop it before starting a receive-only observer.'
    }
    if (-not $existing) {
        [void](New-Item -ItemType Directory -Path $output -Force)
        $env:PYTHONUTF8 = '1'
        $arguments = @('-B','-u','-m','professor_action.presentation_sim','--interface',('"{0}"' -f $link.name))
        if ($Action -eq 'Rehearse') { $arguments += '--rehearsal' }
        if ($Action -eq 'Observe') { $arguments += '--receive-only' }
        if ($EchoWorker) {
            if ($EchoWorker -notmatch '^http://127\.0\.0\.1:\d+$') { throw 'EchoWorker must be a loopback HTTP origin.' }
            $arguments += @('--echo-worker',$EchoWorker)
        }
        $child = Start-Process -FilePath $python -ArgumentList $arguments -WindowStyle Hidden -PassThru -WorkingDirectory $project -RedirectStandardOutput (Join-Path $output 'sim-output.log') -RedirectStandardError (Join-Path $output 'sim-errors.log')
        $limit = (Get-Date).AddSeconds(100)
        do {
            if ($child.HasExited) { throw "G1 controller exited. See $output\sim-errors.log." }
            if ((Get-Date) -gt $limit) { throw "Controller startup timed out. See $output\sim-errors.log." }
            Start-Sleep -Milliseconds 300
            $existing = Get-Instructor
        } until ($existing -and $existing.interface.name -eq $link.name)
    }
    Write-Host "G1 instructor on $($link.name) ($($link.address)). Observer: http://127.0.0.1:8774/"
    if ($Action -eq 'Rehearse') {
        if ($existing.output.state -eq 'idle') {
            & $python -B -m professor_action.g1_session arm --interface sim | Out-Null
            if ($LASTEXITCODE -ne 0) { throw 'Could not engage the simulated G1.' }
        }
        $existing = Get-Instructor
        if (-not $existing.output.engaged) { throw "Simulated G1 failed to engage: $($existing.output.state) $($existing.output.fault)" }
        Write-Host 'The simulated G1 is engaged.'
    } elseif ($existing.output.receive_only) {
        Write-Host 'Receive-only session. The laptop is monitoring feedback with no motor publisher.'
    } else {
        Write-Host "Motor state: $($existing.output.state). Use -Interface '$Interface' -Action Arm when ready."
    }
    & $python -B -m professor_action.presentation_phone
    if ($LASTEXITCODE -ne 0) { throw 'The laptop instructor is running. The native iPhone API is unavailable.' }
    & $python -B -m professor_action.presentation_pairing
    if ($LASTEXITCODE -ne 0) { throw 'Could not verify the phone pairing codes.' }
} finally { Pop-Location }
