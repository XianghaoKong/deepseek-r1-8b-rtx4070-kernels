$ErrorActionPreference = 'Stop'
$workspace = (Resolve-Path "$PSScriptRoot/../..").Path
$work = "$workspace/work/r1-ffn-wide"
$data = (New-Item -Force -ItemType Directory "$work/data").FullName
$toolsDir = "$workspace/work/r1-flashinfer"
$dump = (Get-ChildItem "$toolsDir/cuda_cuobjdump-*/bin/cuobjdump.exe").FullName
$disasm = (Get-ChildItem "$toolsDir/cuda_nvdisasm-*/bin/nvdisasm.exe").DirectoryName
$stockObj = "$workspace/work/r1-fusion-b12734/build-ninja/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/mmvq.cu.obj"
$stockKernel = '_Z13mul_mat_vec_qIL9ggml_type12ELi1ELb1ELb0ELb0EEvPKvS2_PKi31ggml_cuda_mm_fusion_args_devicePfj5uint3jjjS7_jjjS7_jjjj'
$oldPath = $env:Path
try {
    $env:Path = "$disasm;$oldPath"
    $instructions = @{}
    foreach ($version in 'stock','A','B','C') {
        $obj = if ($version -eq 'stock') { $stockObj } else { "$work/mmvq.obj" }
        $symbol = if ($version -in 'stock','A') { $stockKernel } else {
            $flag = if ($version -eq 'C') { 1 } else { 0 }
            '_Z18r1_ffn_weight_readILb' + $flag + 'EEvPK10block_q4_KS2_PK10block_q8_1Pf'
        }
        $raw = @(& $dump -arch sm_89 -sass -fun $symbol $obj)
        if ($LASTEXITCODE) { throw "Disassembly failed for $version" }
        $raw | Set-Content -Encoding utf8 -LiteralPath "$data/sass-$version.txt"
        $instructions[$version] = @($raw | ForEach-Object {
            if ($_ -match '/\*([a-fA-F0-9]+)\*/\s*(.*?)\s*;\s*/\*') { "$($Matches[1])  $($Matches[2])" }
        })
    }
    if ($instructions.A.Count -lt 200 -or ($instructions.A -join "`n") -ne ($instructions.stock -join "`n")) {
        throw 'A differs from the stock sm_89 instruction stream'
    }
    $scalar = @($instructions.B | Where-Object { $_ -match '\bLDG\.E R\d+, \[R\d+\.64\+0x1[048c]\]' })
    $vector = @($instructions.C | Where-Object { $_ -match '\bLDG\.E\.128\b' })
    if ($scalar.Count -ne 8 -or $vector.Count -ne 2) { throw 'Unexpected weight load instruction count' }
    @("A matches the stock kernel ($($instructions.A.Count) SASS instructions).", '',
        'B: packed Q4 weight loads across up and gate') + $scalar +
        @('', 'C: packed Q4 weight loads across up and gate') + $vector |
        Set-Content -Encoding utf8 -LiteralPath "$PSScriptRoot/weight-loads.txt"
} finally { $env:Path = $oldPath }
