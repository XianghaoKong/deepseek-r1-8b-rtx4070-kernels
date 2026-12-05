$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$rootDir = (Resolve-Path "$source/../..").Path
$old = (Resolve-Path "$rootDir/work/r1-ffn-warp4").Path
$common = (Resolve-Path "$rootDir/work/r1-ffn-sparse2").Path
$work = (New-Item -Force -ItemType Directory "$rootDir/work/r1-ffn-early").FullName
$bin = (New-Item -Force -ItemType Directory "$work/bin").FullName
. "$rootDir/work/r1-qk/env.ps1"
& python "$source/prepare_early.py"
if ($LASTEXITCODE) { throw 'Source preparation failed' }
Push-Location $buildDir
try {
    $rule=(Get-Content -Raw -LiteralPath "$old/compile.cmd").Trim()
    if (!$rule.Contains("$old\mmvq.cu") -or !$rule.Contains(' -x cu ')) { throw 'Unexpected D compile rule' }
    $rule=$rule.Replace($old,$work).Replace(' -x cu '," -I""$source"" -x cu ")
    Set-Content -LiteralPath "$work/compile.cmd" $rule -Encoding ascii
    & "$work/compile.cmd"
    if ($LASTEXITCODE) { throw 'CUDA compile failed' }
    $replaced=0
    $objects=@(foreach ($inputObj in (Get-Content -LiteralPath "$old/objects.rsp")) {
        if ($inputObj.Trim('"') -eq "$old\mmvq.obj") { $replaced++; '"' + $work + '\mmvq.obj"' }
        else { $inputObj }
    })
    if ($replaced -ne 1) { throw 'Expected one mmvq object' }
    Set-Content -LiteralPath "$work/objects.rsp" $objects -Encoding ascii
    Get-ChildItem -LiteralPath "$old/bin" -Filter '*.dll' -File | Where-Object Name -ne 'ggml-cuda.dll' | Copy-Item -Destination $bin -Force
    & link.exe /nologo "@$work/objects.rsp" "/out:$bin/ggml-cuda.dll" "/implib:$work/early.lib" /dll /version:1.0 /machine:x64 /INCREMENTAL:NO "/LIBPATH:$cuda/lib/x64"
    if ($LASTEXITCODE) { throw 'CUDA link failed' }
    foreach ($driver in @('measure','interleave')) {
        & cl.exe /nologo /EHsc /O2 /MD /std:c++17 /utf-8 /DNOMINMAX "/I$common" "/I$base/llama.cpp/include" "/I$base/llama.cpp/ggml/include" "$work/$driver.cpp" "/Fo$work/$driver.obj" "/Fe$bin/$driver.exe" /link "$buildDir/src/llama.lib" "$buildDir/ggml/src/ggml.lib" "$buildDir/ggml/src/ggml-base.lib"
        if ($LASTEXITCODE) { throw "$driver compile failed" }
    }
} finally { Pop-Location }
