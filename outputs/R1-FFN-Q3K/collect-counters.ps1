$ErrorActionPreference = 'Stop'
$benchData = (Resolve-Path "$PSScriptRoot/../../work/r1-ffn-q3k/data").Path
$statusFile = Join-Path $benchData 'counter-status.txt'
try {
    Set-Content -LiteralPath $statusFile -Value 'Collecting'
    & python "$PSScriptRoot/run.py" ncu *> "$benchData/counter-session.log"
    if ($LASTEXITCODE) { throw "Nsight Compute collection failed with exit code $LASTEXITCODE" }
    Set-Content -LiteralPath $statusFile -Value 'Completed'
} catch {
    Set-Content -LiteralPath $statusFile -Value "Failed: $($_.Exception.Message)"
    exit 1
}
