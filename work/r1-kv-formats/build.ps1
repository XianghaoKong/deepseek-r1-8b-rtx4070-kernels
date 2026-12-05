param([switch]$StockOnly)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
. "$root/../r1-qk/env.ps1"
& node "$root/prepare.cjs"
if ($LASTEXITCODE) { throw 'Driver preparation failed' }
$bin=(New-Item -ItemType Directory -Force "$root/bin").FullName
Get-ChildItem "$buildDir/bin" -Filter '*.dll' -File | Copy-Item -Destination $bin -Force
& cl.exe /nologo /EHsc /O2 /MD /std:c++17 /utf-8 /DNOMINMAX "/I$base/llama.cpp/include" "/I$base/llama.cpp/ggml/include" "$root/measure.cpp" "/Fo$root/measure.obj" "/Fe$bin/measure.exe" /link "$buildDir/src/llama.lib" "$buildDir/ggml/src/ggml.lib" "$buildDir/ggml/src/ggml-base.lib" dxgi.lib
if ($LASTEXITCODE) { throw 'Measurement driver compilation failed' }
if (!$StockOnly) { & "$root/build-backend.ps1" }
