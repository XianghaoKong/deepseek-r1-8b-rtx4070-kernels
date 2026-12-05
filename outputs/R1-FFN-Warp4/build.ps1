$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$rootDir = (Resolve-Path "$source/../..").Path
$prior = (Resolve-Path "$rootDir/work/r1-ffn-sparse2").Path
$headers = (Resolve-Path "$source/../R1-FFN-Sparse-2").Path
$work = (New-Item -Force -ItemType Directory "$rootDir/work/r1-ffn-warp4").FullName
$bin = (New-Item -Force -ItemType Directory "$work/bin").FullName
. "$rootDir/work/r1-qk/env.ps1"
& python "$source/prepare.py"
if ($LASTEXITCODE) { throw 'Could not generate the isolated sources' }
$ninja = "$vs/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"
Push-Location $buildDir
try {
    $rule = @(& $ninja -t commands 'ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/mmvq.cu.obj')[-1]
    $cut = $rule.IndexOf(' -MD -MT ')
    if ($cut -lt 1) { throw 'Missing mmvq compile rule' }
    $rule=$rule.Substring(0,$cut) + " -I""$srcDir"" -I""$source"" -I""$headers"" -x cu -c ""$work\mmvq.cu"" -o ""$work\mmvq.obj"""
    Set-Content -LiteralPath "$work/compile.cmd" "@$rule" -Encoding ascii
    & "$work/compile.cmd"
    if ($LASTEXITCODE) { throw 'CUDA compilation failed' }
    $replaced=0
    $inputs=@(foreach ($entry in (Get-Content -LiteralPath "$prior/objects.rsp")) {
        if ($entry.Trim('"') -eq "$prior\mmvq.obj") { $replaced++; '"' + $work + '\mmvq.obj"' }
        else { $entry }
    })
    if ($replaced -ne 1) { throw 'Could not identify the previous mmvq object' }
    Set-Content -LiteralPath "$work/objects.rsp" $inputs -Encoding ascii
    Get-ChildItem "$prior/bin" -Filter '*.dll' -File | Where-Object Name -ne 'ggml-cuda.dll' | Copy-Item -Destination $bin -Force
    & link.exe /nologo "@$work/objects.rsp" "/out:$bin/ggml-cuda.dll" "/implib:$work/residual.lib" /dll /version:1.0 /machine:x64 /INCREMENTAL:NO "/LIBPATH:$cuda/lib/x64"
    if ($LASTEXITCODE) { throw 'CUDA link failed' }
    foreach ($driver in @('measure','interleave')) {
        & cl.exe /nologo /EHsc /O2 /MD /std:c++17 /utf-8 /DNOMINMAX "/I$prior" "/I$base/llama.cpp/include" "/I$base/llama.cpp/ggml/include" "$work/$driver.cpp" "/Fo$work/$driver.obj" "/Fe$bin/$driver.exe" /link "$buildDir/src/llama.lib" "$buildDir/ggml/src/ggml.lib" "$buildDir/ggml/src/ggml-base.lib"
        if ($LASTEXITCODE) { throw "$driver compilation failed" }
    }
} finally { Pop-Location }
