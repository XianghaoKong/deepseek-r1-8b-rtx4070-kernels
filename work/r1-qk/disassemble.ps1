param([string]$Report)
$ErrorActionPreference='Stop'
$binTools=Join-Path $PSScriptRoot '..\r1-flashinfer'
$cuobj=(Get-ChildItem "$binTools\cuda_cuobjdump-*\bin\cuobjdump.exe").FullName
$nvdis=(Get-ChildItem "$binTools\cuda_nvdisasm-*\bin\nvdisasm.exe").DirectoryName
$env:Path="$nvdis;$env:Path"
$original=(Get-ChildItem "$(Join-Path $PSScriptRoot '..\r1-fusion-b12734\build-ninja')" -Filter 'mmvq.cu.obj' -Recurse).FullName
$symbol='_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj'
& $cuobj -arch sm_89 -sass -fun $symbol $original | Set-Content "$PSScriptRoot\baseline.sass" -Encoding utf8
if($LASTEXITCODE){throw 'Baseline disassembly failed'}
& $cuobj -arch sm_89 -sass -fun $symbol "$PSScriptRoot\mmvq.obj" | Set-Content "$PSScriptRoot\experiment.sass" -Encoding utf8
if($LASTEXITCODE){throw 'Experiment disassembly failed'}
if ($Report) {
    & (Get-Command ncu.exe).Source --import $Report --page source --print-source sass | Set-Content "$PSScriptRoot/old-ncu-sass.txt" -Encoding utf8
    if ($LASTEXITCODE) { throw 'Nsight Compute import failed' }
} else {
    Copy-Item -LiteralPath "$PSScriptRoot/../../outputs/R1-QK-Quantization/recorded-sass.txt" -Destination "$PSScriptRoot/old-ncu-sass.txt" -Force
}
& node "$PSScriptRoot\inspect-sass.cjs"
if($LASTEXITCODE){throw 'SASS check failed'}
