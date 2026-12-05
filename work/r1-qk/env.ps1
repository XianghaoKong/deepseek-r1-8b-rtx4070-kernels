$expDir = $PSScriptRoot
. "$expDir/../../tools/devshell.ps1"
$base = (Resolve-Path "$expDir/../r1-fusion-b12734").Path
$srcDir = "$base/llama.cpp/ggml/src/ggml-cuda"
$buildDir = "$base/build-ninja"
