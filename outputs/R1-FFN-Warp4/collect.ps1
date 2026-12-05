$ErrorActionPreference='Stop'
$work=(Resolve-Path "$PSScriptRoot/../../work/r1-ffn-warp4").Path
$dest=(New-Item -ItemType Directory -Force "$work/ncu-layer0").FullName
$status=Join-Path $dest 'status.txt'
try {
    Set-Content -LiteralPath $status 'Collecting'
    & python -u "$PSScriptRoot/ncu_warp4.py" *> "$dest/session.log"
    if ($LASTEXITCODE) { throw "Nsight Compute returned $LASTEXITCODE" }
    Set-Content -LiteralPath $status 'Completed'
} catch {
    Set-Content -LiteralPath $status "Failed: $($_.Exception.Message)"
    exit 1
}
