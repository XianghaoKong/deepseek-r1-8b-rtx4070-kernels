param([string[]]$ProfileArgs = @())
$ErrorActionPreference = 'Stop'
$work = (Resolve-Path "$PSScriptRoot/../../work/r1-ffn-sparse2").Path
$dest = (New-Item -ItemType Directory -Force "$work/ncu-layer0").FullName
$status = Join-Path $dest 'status.txt'
try {
    Set-Content -LiteralPath $status -Value 'Collecting'
    & python -u "$PSScriptRoot/profile_layer0.py" @ProfileArgs *> "$dest/session.log"
    if ($LASTEXITCODE) { throw "Nsight Compute returned $LASTEXITCODE" }
    Set-Content -LiteralPath $status -Value 'Completed'
} catch {
    Set-Content -LiteralPath $status -Value "Failed: $($_.Exception.Message)"
    exit 1
}
