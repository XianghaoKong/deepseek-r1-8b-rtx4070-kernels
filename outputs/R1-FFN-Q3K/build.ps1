param([ValidateSet('All','Backend','Driver')][string]$Part = 'All')
$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$workspace = (Resolve-Path "$source/../..").Path
$work = (New-Item -Force -ItemType Directory "$workspace/work/r1-ffn-q3k").FullName
$bin = (New-Item -Force -ItemType Directory "$work/bin").FullName
. "$workspace/work/r1-qk/env.ps1"
if ($Part -ne 'Driver') {
    & python -c "import subprocess,sys,pathlib; pathlib.Path(sys.argv[2]).write_bytes(subprocess.check_output(['git','-C',sys.argv[1],'show','HEAD:ggml/src/ggml-cuda/mmvq.cu']))" "$base/llama.cpp" "$work/mmvq.cu"
    if ($LASTEXITCODE) { throw 'Cannot read stock MMVQ source' }
    $ninja = "$vs/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"
    $rule = @(& $ninja -C $buildDir -t commands ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/mmvq.cu.obj)[-1]
    $cut = $rule.IndexOf(' -MD -MT ')
    if ($cut -lt 1) { throw 'Missing nvcc rule' }
    $rule = $rule.Substring(0,$cut) + ' -I"' + $srcDir + '" -x cu -c "' + $work + '\mmvq.cu" -o "' + $work + '\mmvq.obj"'
    Set-Content -LiteralPath "$work/compile.cmd" "@$rule" -Encoding ascii
    Push-Location $buildDir
    try {
        & "$work/compile.cmd"
        if ($LASTEXITCODE) { throw 'Stock MMVQ compilation failed' }
        $edges = Get-Content build.ninja
        $edge = ($edges | Select-String '^build bin\\ggml-cuda\.dll ').LineNumber
        $objects = ($edges[$edge-1] -split 'Release ',2)[1].Split('|')[0].Trim() -split ' '
        $libs = (($edges[$edge..($edge+10)] | Select-String '^  LINK_LIBRARIES = ').Line -split ' = ',2)[1]
        if (!$libs -or @($objects | Where-Object { $_ -like '*\mmvq.cu.obj' }).Count -ne 1) { throw 'Missing link inputs' }
        $inputs = @($objects | ForEach-Object { if ($_ -like '*\mmvq.cu.obj') { '"' + $work + '\mmvq.obj"' } else { $_ } }) + $libs
        Set-Content -LiteralPath "$work/objects.rsp" $inputs -Encoding ascii
        Get-ChildItem "$buildDir/bin" -Filter '*.dll' -File | Where-Object Name -ne 'ggml-cuda.dll' | Copy-Item -Destination $bin -Force
        & link.exe /nologo "@$work/objects.rsp" "/out:$bin/ggml-cuda.dll" "/implib:$work/stock-mmvq.lib" /dll /version:1.0 /machine:x64 /INCREMENTAL:NO "/LIBPATH:$cuda/lib/x64"
        if ($LASTEXITCODE) { throw 'CUDA link failed' }
    } finally { Pop-Location }
}
if ($Part -ne 'Backend') {
    & cl.exe /nologo /EHsc /O2 /MD /std:c++17 /utf-8 /DNOMINMAX "/I$base/llama.cpp/include" "/I$base/llama.cpp/ggml/include" "$source/measure.cpp" "/Fo$work/measure.obj" "/Fe$bin/measure.exe" /link "$buildDir/src/llama.lib" "$buildDir/ggml/src/ggml.lib" "$buildDir/ggml/src/ggml-base.lib"
    if ($LASTEXITCODE) { throw 'Measurement driver compilation failed' }
}
