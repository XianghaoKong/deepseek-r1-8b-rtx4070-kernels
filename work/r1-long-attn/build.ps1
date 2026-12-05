$ErrorActionPreference='Stop'
$dir=$PSScriptRoot
. "$dir\..\r1-qk\env.ps1"
$bin=New-Item -ItemType Directory -Force "$dir\bin"
Get-ChildItem "$buildDir\bin" -Filter '*.dll' -File | Copy-Item -Destination $bin -Force
$root="$base\llama.cpp"
& cl.exe /nologo /EHsc /O2 /MD /std:c++17 /utf-8 /DNOMINMAX "/I$root\include" "/I$root\ggml\include" "$dir\measure.cpp" "/Fo$dir\measure.obj" "/Fe$bin\measure.exe" /link "$buildDir\src\llama.lib" "$buildDir\ggml\src\ggml.lib" "$buildDir\ggml\src\ggml-base.lib"
if($LASTEXITCODE){throw 'Attention measurement driver failed to compile'}
