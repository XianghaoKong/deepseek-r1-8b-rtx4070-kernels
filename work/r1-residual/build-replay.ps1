param([string]$BinName='bin-verified')
$ErrorActionPreference='Stop'
. "$PSScriptRoot\env.ps1"
& cl.exe /nologo /EHsc /O2 /MD /std:c++17 "/I$base\llama.cpp\include" "/I$base\llama.cpp\ggml\include" "$expDir\replay.cpp" "/Fo$expDir\replay.obj" "/Fe$expDir\$BinName\replay.exe" /link "$buildDir\src\llama.lib" "$buildDir\ggml\src\ggml.lib" "$buildDir\ggml\src\ggml-base.lib" "$expDir\norm-cuda.lib"
if($LASTEXITCODE) {throw 'Replay build failed'}
