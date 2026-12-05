$ErrorActionPreference='Stop'
$expDir=(Resolve-Path "$PSScriptRoot\..\..\work\warp-ab").Path
$base=(Resolve-Path "$expDir\..\r1-fusion-b12734").Path
$buildDir="$base\build-ninja"
$srcDir="$base\llama.cpp\ggml\src\ggml-cuda"
. "$PSScriptRoot/../../tools/devshell.ps1"
$cudaDir=$cuda
$ninjaExe="$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
$compile=(& $ninjaExe -C $buildDir -t commands bin/ggml-cuda.dll | Where-Object { $_ -match ' -MT .*mmvq\.cu\.obj ' } | Select-Object -First 1)
if (!$compile) {throw 'Missing CUDA compiler rule in existing build'}
$compile=$compile.Substring(0,$compile.IndexOf(' -MD -MT ')) + " -I`"$srcDir`" -x cu -c `"$PSScriptRoot\mmvq.cu`" -o `"$expDir\mmvq.obj`""
Set-Content "$expDir\compile.cmd" "@$compile" -Encoding ascii
Push-Location $buildDir
try {
& "$expDir\compile.cmd"
if ($LASTEXITCODE) {throw 'CUDA compilation failed'}
$ninja=Get-Content build.ninja
$edge=($ninja | Select-String '^build bin\\ggml-cuda\.dll ').LineNumber
$objects=($ninja[$edge-1] -split 'Release ',2)[1].Split('|')[0].Trim() -split ' '
$libs=(($ninja[$edge..($edge+10)] | Select-String '^  LINK_LIBRARIES = ').Line -split ' = ',2)[1]
if ($objects.Count -lt 50 -or !$libs) {throw 'Missing link inputs'}
$response=@($objects | ForEach-Object { if ($_ -like '*\mmvq.cu.obj') { '"'+$expDir+'\mmvq.obj"' } else { $_ } }) + $libs
Set-Content "$expDir\ab.rsp" $response -Encoding ascii
$bin="$expDir\bin"
New-Item -ItemType Directory -Force $bin | Out-Null
Get-ChildItem "$buildDir\bin" -File | Where-Object Name -ne 'ggml-cuda.dll' | Copy-Item -Destination $bin -Force
& link.exe /nologo "@$expDir\ab.rsp" "/out:$bin\ggml-cuda.dll" "/implib:$expDir\ggml-cuda.lib" /dll /version:1.0 /machine:x64 /INCREMENTAL:NO "/LIBPATH:$cudaDir\lib\x64"
if ($LASTEXITCODE) {throw 'Link failed'}

} finally { Pop-Location }