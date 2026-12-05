$ErrorActionPreference='Stop'
. "$PSScriptRoot\env.ps1"
& node "$expDir\prepare.cjs"
if($LASTEXITCODE) {throw 'Source preparation failed'}
$ninja="$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
$compile=(& $ninja -C $buildDir -t commands bin/ggml-cuda.dll | Where-Object {$_ -match ' -MT .*\\mmvq\.cu\.obj '})
if(!($compile -is [string])) {throw 'Ambiguous ggml compiler rule'}
$compile=$compile.Substring(0,$compile.IndexOf(' -MD -MT ')) + " -I`"$srcDir`" -x cu -c `"$expDir\mmvq.cu`" -o `"$expDir\mmvq.obj`""
Set-Content "$expDir\compile.cmd" "@$compile" -Encoding ascii
Push-Location $buildDir
try {
    & "$expDir\compile.cmd"
    if($LASTEXITCODE){throw 'ggml compile failed'}
    $edges=Get-Content build.ninja
    $edge=($edges | Select-String '^build bin\\ggml-cuda\.dll ').LineNumber
    $objects=($edges[$edge-1] -split 'Release ',2)[1].Split('|')[0].Trim() -split ' '
    $libs=(($edges[$edge..($edge+10)] | Select-String '^  LINK_LIBRARIES = ').Line -split ' = ',2)[1]
    if(!$libs -or @($objects | Where-Object {$_ -like '*\mmvq.cu.obj'}).Length -ne 1) {throw 'Missing link inputs'}
    $response=@($objects | ForEach-Object {if($_ -like '*\mmvq.cu.obj'){'"'+$expDir+'\mmvq.obj"'}else{$_}}) + $libs
    Set-Content "$expDir\objects.rsp" $response -Encoding ascii
    $bin=New-Item -ItemType Directory -Path "$expDir\bin" -Force
    Get-ChildItem "$buildDir\bin" -File | Where-Object Name -ne 'ggml-cuda.dll' | Copy-Item -Destination $bin -Force
    & link.exe /nologo "@$expDir\objects.rsp" "/out:$bin\ggml-cuda.dll" "/implib:$expDir\qk-cuda.lib" /dll /version:1.0 /machine:x64 /INCREMENTAL:NO "/LIBPATH:$cuda\lib\x64"
    if($LASTEXITCODE){throw 'ggml link failed'}
    & cl.exe /nologo /EHsc /O2 /MD /std:c++17 "/I$base\llama.cpp\include" "/I$base\llama.cpp\ggml\include" "$expDir\replay.cpp" "/Fo$expDir\replay.obj" "/Fe$bin\replay.exe" /link "$buildDir\src\llama.lib" "$buildDir\ggml\src\ggml.lib" "$buildDir\ggml\src\ggml-base.lib" "$expDir\qk-cuda.lib"
    if($LASTEXITCODE){throw 'Replay compile failed'}
} finally {Pop-Location}
