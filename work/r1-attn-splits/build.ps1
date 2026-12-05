param([ValidateSet('Backend','Driver','All')][string]$Part='All')
$ErrorActionPreference='Stop'
$splitRoot=$PSScriptRoot
. "$splitRoot/../r1-qk/env.ps1"
$bin=(New-Item -ItemType Directory -Force "$splitRoot/bin").FullName
$stock=(New-Item -ItemType Directory -Force "$splitRoot/stock").FullName
if ($Part -ne 'Driver') {
    & node "$splitRoot/prepare.cjs"
    if ($LASTEXITCODE) { throw 'Source preparation failed' }
    $ninja="$vs/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"
    $target='ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/template-instances/fattn-vec-instance-f16-f16.cu.obj'
    $compile=@(& $ninja -C $buildDir -t commands $target)[-1]
    $cut=$compile.IndexOf(' -MD -MT ')
    if ($cut -lt 1) { throw 'Missing NVCC compile rule' }
    $compile=$compile.Substring(0,$cut) + " -I`"$srcDir`" -x cu -c `"$splitRoot\generated\fattn-vec-instance-f16-f16.cu`" -o `"$splitRoot\fattn.obj`""
    Set-Content "$splitRoot/compile.cmd" "@$compile" -Encoding ascii
    Push-Location $buildDir
    try {
        & "$splitRoot/compile.cmd"
        if ($LASTEXITCODE) { throw 'F16 attention compilation failed' }
        $edges=Get-Content build.ninja
        $edge=($edges | Select-String '^build bin\\ggml-cuda\.dll ').LineNumber
        $objects=($edges[$edge-1] -split 'Release ',2)[1].Split('|')[0].Trim() -split ' '
        $libs=(($edges[$edge..($edge+10)] | Select-String '^  LINK_LIBRARIES = ').Line -split ' = ',2)[1]
        $match='*\template-instances\fattn-vec-instance-f16-f16.cu.obj'
        if (!$libs -or @($objects | Where-Object {$_ -like $match}).Count -ne 1) { throw 'Missing link inputs' }
        $inputs=@($objects | ForEach-Object {if ($_ -like $match) {'"'+$splitRoot+'\fattn.obj"'} else {$_}}) + $libs
        Set-Content "$splitRoot/objects.rsp" $inputs -Encoding ascii
        Get-ChildItem "$buildDir/bin" -Filter '*.dll' -File | Copy-Item -Destination $stock -Force
        Get-ChildItem "$stock/*.dll" -File | Where-Object Name -ne 'ggml-cuda.dll' | Copy-Item -Destination $bin -Force
        & link.exe /nologo "@$splitRoot/objects.rsp" "/out:$bin/ggml-cuda.dll" "/implib:$splitRoot/splits.lib" /dll /version:1.0 /machine:x64 /INCREMENTAL:NO "/LIBPATH:$cuda/lib/x64"
        if ($LASTEXITCODE) { throw 'Private CUDA DLL link failed' }
    } finally { Pop-Location }
}
if ($Part -ne 'Backend') {
    & cl.exe /nologo /EHsc /O2 /MD /std:c++17 /utf-8 /DNOMINMAX "/I$base/llama.cpp/include" "/I$base/llama.cpp/ggml/include" "$splitRoot/measure.cpp" "/Fo$splitRoot/measure.obj" "/Fe$bin/measure.exe" /link "$buildDir/src/llama.lib" "$buildDir/ggml/src/ggml.lib" "$buildDir/ggml/src/ggml-base.lib"
    if ($LASTEXITCODE) { throw 'Measurement driver compilation failed' }
    Copy-Item -LiteralPath "$bin/measure.exe" -Destination $stock -Force
}
