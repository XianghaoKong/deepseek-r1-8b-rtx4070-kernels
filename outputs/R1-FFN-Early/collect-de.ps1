$ErrorActionPreference = 'Stop'
$workDir = (Resolve-Path "$PSScriptRoot/../../work/r1-ffn-early").Path
$dest = (New-Item -ItemType Directory -Force "$workDir/ncu-layer0-de").FullName
$statusFile = Join-Path $dest 'status.txt'
try {
    Set-Content -LiteralPath $statusFile 'Collecting'
    & python -u "$PSScriptRoot/profile_de.py" *> "$dest/session.log"
    if ($LASTEXITCODE) { throw "Nsight Compute collector returned $LASTEXITCODE" }
    Set-Content -LiteralPath $statusFile 'Completed'
} catch {
    Add-Content -LiteralPath "$dest/session.log" -Value $_.Exception.Message
    Set-Content -LiteralPath $statusFile "Failed: $($_.Exception.Message)"
    exit 1
}
