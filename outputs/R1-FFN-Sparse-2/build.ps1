param([ValidateSet('All','Backend','Driver')][string]$Part = 'All', [switch]$Interleaved)
$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$workspace = (Resolve-Path "$source/../..").Path
$work = (New-Item -Force -ItemType Directory "$workspace/work/r1-ffn-sparse2").FullName
$binDir = if ($Interleaved) { 'bin-interleaved' } else { 'bin' }
$bin = (New-Item -Force -ItemType Directory "$work/$binDir").FullName
. "$workspace/work/r1-qk/env.ps1"
& python "$source/prepare.py"
if ($LASTEXITCODE) { throw 'Cannot prepare isolated sources' }
if ($Part -ne 'Driver') {
    $ninja = "$vs/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"
    Push-Location $buildDir
    try {
        foreach ($unit in @('ggml-cuda','mmvq')) {
            $rule = @(& $ninja -t commands "ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/$unit.cu.obj")[-1]
            $cut = $rule.IndexOf(' -MD -MT ')
            if ($cut -lt 1) { throw "Missing nvcc rule for $unit" }
            $rule = $rule.Substring(0,$cut) + " -I""$srcDir"" -I""$source"" -x cu -c ""$work\$unit.cu"" -o ""$work\$unit.obj"""
            Set-Content -LiteralPath "$work/compile-$unit.cmd" "@$rule" -Encoding ascii
            & "$work/compile-$unit.cmd"
            if ($LASTEXITCODE) { throw "Cannot compile $unit" }
        }
        $edges = Get-Content build.ninja
        $edge = ($edges | Select-String '^build bin\\ggml-cuda\.dll ').LineNumber
        $objects = ($edges[$edge-1] -split 'Release ',2)[1].Split('|')[0].Trim() -split ' '
        $libs = (($edges[$edge..($edge+10)] | Select-String '^  LINK_LIBRARIES = ').Line -split ' = ',2)[1]
        $custom = 0
        $inputs = @(foreach ($obj in $objects) {
            if ($obj -match '\\(mmvq|ggml-cuda)\.cu\.obj$') { $custom++; '"' + $work + '\' + $Matches[1] + '.obj"' }
            else { $obj }
        }) + $libs
        if (!$libs -or $custom -ne 2) { throw 'Missing link inputs' }
        Set-Content -LiteralPath "$work/objects.rsp" $inputs -Encoding ascii
        Get-ChildItem "$buildDir/bin" -Filter '*.dll' -File | Where-Object Name -ne 'ggml-cuda.dll' | Copy-Item -Destination $bin -Force
        & link.exe /nologo "@$work/objects.rsp" "/out:$bin/ggml-cuda.dll" "/implib:$work/residual.lib" /dll /version:1.0 /machine:x64 /INCREMENTAL:NO "/LIBPATH:$cuda/lib/x64"
        if ($LASTEXITCODE) { throw 'CUDA link failed' }
    } finally { Pop-Location }
}
if ($Part -ne 'Backend') {
    $driver = if ($Interleaved) { "$source/interleave.cpp" } else { "$work/measure.cpp" }
    & cl.exe /nologo /EHsc /O2 /MD /std:c++17 /utf-8 /DNOMINMAX "/I$work" "/I$base/llama.cpp/include" "/I$base/llama.cpp/ggml/include" "$driver" "/Fo$work/$binDir-driver.obj" "/Fe$bin/measure.exe" /link "$buildDir/src/llama.lib" "$buildDir/ggml/src/ggml.lib" "$buildDir/ggml/src/ggml-base.lib"
    if ($LASTEXITCODE) { throw 'Measurement driver compilation failed' }
}
