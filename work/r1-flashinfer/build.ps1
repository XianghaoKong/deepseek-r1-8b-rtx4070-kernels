$ErrorActionPreference='Stop'
. "$PSScriptRoot\env.ps1"
& node "$expDir\prepare.cjs"
if($LASTEXITCODE){throw 'Source preparation failed'}
& "$cuda\bin\nvcc.exe" -arch=sm_89 -std=c++17 -use_fast_math -O2 -Xcompiler=-MD -Xcompiler=/Zc:preprocessor -I "$expDir\flashinfer\include" -c "$expDir\flash.cu" -o "$expDir\flash.obj"
if($LASTEXITCODE){throw 'FlashInfer compile failed'}
$ninja="$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
$compile=(& $ninja -C $buildDir -t commands bin/ggml-cuda.dll | Where-Object {$_ -match ' -MT .*\\norm\.cu\.obj '})
if(!($compile -is [string])) {throw 'Ambiguous ggml compiler rule'}
$compile=$compile.Substring(0,$compile.IndexOf(' -MD -MT ')) + " -I`"$srcDir`" -x cu -c `"$expDir\norm.cu`" -o `"$expDir\norm.obj`""
Set-Content "$expDir\norm-build.cmd" "@$compile" -Encoding ascii
Push-Location $buildDir
try {
    & "$expDir\norm-build.cmd"
    if($LASTEXITCODE){throw 'ggml compile failed'}
    $edges=Get-Content build.ninja
    $edge=($edges | Select-String '^build bin\\ggml-cuda\.dll ').LineNumber
    $objects=($edges[$edge-1] -split 'Release ',2)[1].Split('|')[0].Trim() -split ' '
    $libs=(($edges[$edge..($edge+10)] | Select-String '^  LINK_LIBRARIES = ').Line -split ' = ',2)[1]
    if($objects.Count -lt 50 -or !$libs){throw 'Missing ggml link inputs'}
    $response=@($objects | ForEach-Object { if ($_ -like '*\norm.cu.obj') { '"'+$expDir+'\norm.obj"' } else { $_ } }) + ('"'+$expDir+'\flash.obj"') + $libs
    Set-Content "$expDir\objects.rsp" $response -Encoding ascii
    $bin="$expDir\bin-verified"
    New-Item -ItemType Directory -Force $bin | Out-Null
    Get-ChildItem "$buildDir\bin" -File | Where-Object Name -ne 'ggml-cuda.dll' | Copy-Item -Destination $bin -Force
    & link.exe /nologo "@$expDir\objects.rsp" "/out:$bin\ggml-cuda.dll" "/implib:$expDir\norm-cuda.lib" /dll /version:1.0 /machine:x64 /INCREMENTAL:NO "/LIBPATH:$cuda\lib\x64"
    if($LASTEXITCODE){throw 'ggml link failed'}
} finally {Pop-Location}
