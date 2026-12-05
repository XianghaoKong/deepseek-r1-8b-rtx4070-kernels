$ErrorActionPreference='Stop'
$root=$PSScriptRoot
. "$root/../r1-qk/env.ps1"
& node "$root/prepare-backend.cjs"
if ($LASTEXITCODE) { throw 'Attention header preparation failed' }
$ninja="$vs/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"
$name='fattn-vec-instance-q8_0-q8_0.cu'
$target="ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/template-instances/$name.obj"
$rule=@(& $ninja -C $buildDir -t commands $target)[-1]
$cut=$rule.IndexOf(' -MD -MT ')
if ($cut -lt 1) { throw 'Missing compiler rule' }
$rule=$rule.Substring(0,$cut) + " -I`"$srcDir`" -x cu -c `"$root\generated\$name`" -o `"$root\fattn-q8.obj`""
Set-Content "$root/compile.cmd" "@$rule" -Encoding ascii
Push-Location $buildDir
try {
    & "$root/compile.cmd"
    if ($LASTEXITCODE) { throw 'Q8 Attention compilation failed' }
    $edges=Get-Content build.ninja
    $edge=($edges | Select-String '^build bin\\ggml-cuda\.dll ').LineNumber
    $objects=($edges[$edge-1] -split 'Release ',2)[1].Split('|')[0].Trim() -split ' '
    $libs=(($edges[$edge..($edge+10)] | Select-String '^  LINK_LIBRARIES = ').Line -split ' = ',2)[1]
    $pattern="*\template-instances\$name.obj"
    if (!$libs -or @($objects | Where-Object {$_ -like $pattern}).Count -ne 1) { throw 'Missing original link inputs' }
    $inputs=@($objects | ForEach-Object {if ($_ -like $pattern) {'"'+$root+'\fattn-q8.obj"'} else {$_}}) + $libs
    Set-Content "$root/objects.rsp" $inputs -Encoding ascii
    & link.exe /nologo "@$root/objects.rsp" "/out:$root/bin/ggml-cuda.dll" "/implib:$root/q8-17.lib" /dll /version:1.0 /machine:x64 /INCREMENTAL:NO "/LIBPATH:$cuda/lib/x64"
    if ($LASTEXITCODE) { throw 'Private CUDA DLL link failed' }
} finally { Pop-Location }
