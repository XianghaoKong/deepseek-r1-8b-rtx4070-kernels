[CmdletBinding()]
param([switch]$PrepareOnly)
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path $PSScriptRoot -Parent) 'work\r1-fusion-b12734'
$src = Join-Path $root 'llama.cpp'
$build = Join-Path $root 'build-ninja'
$commit = '52f6e0247a5a7b0aecaa8e70ac128f6942899c4c'
New-Item -ItemType Directory -Path $root -Force | Out-Null
$modelRoot = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $env:USERPROFILE '.ollama\models' }
$manifest = Get-Content -Raw -LiteralPath (Join-Path $modelRoot 'manifests\registry.ollama.ai\library\deepseek-r1\8b') | ConvertFrom-Json
$layer = @($manifest.layers | Where-Object mediaType -eq 'application/vnd.ollama.image.model')
if ($layer.Count -ne 1) { throw 'Expected one model layer.' }
$model = (Get-Item -LiteralPath (Join-Path $modelRoot ('blobs\' + $layer[0].digest.Replace(':','-')))).FullName
if (!(Test-Path -LiteralPath $src)) {
    git clone --quiet --depth 1 --branch b12734 https://github.com/ggml-org/llama.cpp.git $src
    if ($LASTEXITCODE) { throw 'Could not clone llama.cpp b12734.' }
}
if ((git -C $src rev-parse HEAD) -ne $commit) { throw "Unexpected source revision at $src" }
$relative = 'ggml/src/ggml-cuda/mmvq.cu'
$file = Join-Path $src $relative
$lines = @(git -C $src show "HEAD:$relative")
if ($LASTEXITCODE) { throw 'Could not read pinned mmvq.cu.' }
$original = ($lines -join [char]10) + [char]10
$refs = @'
#include <cstdio>
static thread_local const ggml_tensor * r1_trace_main = nullptr;
static thread_local const ggml_tensor * r1_trace_gate = nullptr;
'@
$inc = '#include <cstdint>'
$call = '    mul_mat_vec_q_switch_type(' + [char]10 + '        src0->data, src0->type,'
$launch = '            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,'
$context = @'
    struct r1_clear_refs {
        ~r1_clear_refs() { r1_trace_main = nullptr; r1_trace_gate = nullptr; }
    } clear_refs;
    r1_trace_main = src0;
    r1_trace_gate = fusion ? fusion->gate : nullptr;
'@
$probe = @'
            if (type == GGML_TYPE_Q4_K && c_ncols_dst == 1 && !small_k && !halve_iters &&
                block_nums.x == 12288 && block_nums.y == 1 && block_nums.z == 1 &&
                r1_trace_main && r1_trace_gate &&
                vx == r1_trace_main->data && fusion.gate == r1_trace_gate->data) {
                std::fprintf(stderr, "[r1-pair] main=%s gate=%s grid=%u,%u,%u block=%u,%u,%u\n",
                    r1_trace_main->name, r1_trace_gate->name, block_nums.x, block_nums.y, block_nums.z,
                    block_dims.x, block_dims.y, block_dims.z);
            }
'@
foreach ($anchor in @($inc,$call,$launch)) {
    if ([regex]::Matches($original,[regex]::Escape($anchor)).Count -ne 1) { throw "Unexpected source layout: $anchor" }
}
$instrumented = $original.Replace($inc, ($inc + [char]10 + $refs)).Replace($call, ($context + [char]10 + $call)).Replace($launch, ($probe + [char]10 + $launch))
$current = [IO.File]::ReadAllText($file).Replace([string][char]13,'')
$instrumented = $instrumented.Replace([string][char]13,'')
if ($current -cne $instrumented) {
    if ($current -cne $original) { throw "Existing changes in $file; refusing to overwrite them." }
    [IO.File]::WriteAllText($file, $instrumented, [Text.UTF8Encoding]::new($false))
}
Write-Host "Prepared launch probe at $commit. Model: $model"
if ($PrepareOnly) { return }
$vswhere = Join-Path ([Environment]::GetEnvironmentVariable('ProgramFiles(x86)')) 'Microsoft Visual Studio\Installer\vswhere.exe'
if (!(Test-Path $vswhere)) { throw 'Install Visual Studio 2022 Build Tools with Desktop development with C++.' }
$vsDir = & $vswhere -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vsDir) { throw 'Visual Studio 2022 C++ build tools not found.' }
$cmake = Join-Path $vsDir 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
if (!(Test-Path $cmake)) { $cmake = (Get-Command cmake.exe -ErrorAction Stop).Source }
$devShell = Join-Path $vsDir 'Common7\Tools\Launch-VsDevShell.ps1'
& $devShell -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$ninja = Join-Path $vsDir 'Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
$cudaDir = [Environment]::GetEnvironmentVariable('CUDA_PATH','Machine')
if (!$cudaDir) { $cudaDir = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA\v13.5' }
$nvcc = Join-Path $cudaDir 'bin\nvcc.exe'
if (!(Test-Path -LiteralPath $nvcc)) { throw "CUDA compiler missing: $nvcc" }
if (!(Test-Path -LiteralPath (Join-Path $cudaDir 'include\nvml.h'))) {
    $nvmlDir = Join-Path $root 'nvml-dev-13.5.37'
    $nvmlArchiveName = 'cuda_nvml_dev-windows-x86_64-13.5.37-archive'
    $nvmlInclude = Join-Path $nvmlDir "$nvmlArchiveName\include"
    if (!(Test-Path -LiteralPath (Join-Path $nvmlInclude 'nvml.h'))) {
        $zip = Join-Path $root "$nvmlArchiveName.zip"
        $url = "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvml_dev/windows-x86_64/$nvmlArchiveName.zip"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
        if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne 'd924e700d70099215e0319e9df61403f0c268a14aaebc1354ff5b6ed5dea8f90') {
            throw 'NVIDIA NVML development archive checksum mismatch.'
        }
        Expand-Archive -LiteralPath $zip -DestinationPath $nvmlDir -Force
    }
    if (!(Test-Path -LiteralPath (Join-Path $nvmlInclude 'nvml.h'))) { throw 'NVML header missing after extraction.' }
    $env:INCLUDE = "$nvmlInclude;$env:INCLUDE"
}
$env:Path = (Join-Path $cudaDir 'bin') + ';' + (Join-Path $cudaDir 'bin\x64') + ';' + $env:Path
& $cmake -S $src -B $build -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" "-DCMAKE_CUDA_COMPILER=$nvcc" "-DCUDAToolkit_ROOT=$cudaDir" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON
if ($LASTEXITCODE) { throw 'Configure failed. Check the first CMake error above.' }
$buildLog = Join-Path $root 'last-build.log'
& $cmake --build $build --config Release --target llama-completion --parallel 4 | Tee-Object -FilePath $buildLog
if ($LASTEXITCODE) {
    $firstError = Select-String -LiteralPath $buildLog -Pattern 'fatal error|error (C|LNK)\d+|error:|nvcc fatal' | Select-Object -First 1
    throw "CUDA build failed. $($firstError.Line) See $buildLog"
}
$exe = (Get-ChildItem -LiteralPath $build -Recurse -File -Filter llama-completion.exe | Select-Object -First 1).FullName
if (!$exe) { throw 'llama-completion.exe not found.' }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$log = Join-Path $PSScriptRoot "r1-pair-$stamp.log"
$p = Start-Process -FilePath $exe -ArgumentList @('-m', ('"' + $model + '"'), '-ngl','99','-c','4096','-n','8','-no-cnv','--no-warmup','-p','Hello') -Wait -PassThru -WindowStyle Hidden -RedirectStandardError $log -RedirectStandardOutput (Join-Path $root "stdout-$stamp.txt")
if ($p.ExitCode) { throw "Runner failed ($($p.ExitCode)). See $log" }
$pattern = '\[r1-pair\] main=blk\.(?<layer>\d+)\.ffn_up\.weight gate=blk\.\k<layer>\.ffn_gate\.weight grid=12288,1,1 block=32,4,1'
$hits = Select-String -LiteralPath $log -Pattern $pattern
if (!$hits) { throw "NOT CONFIRMED. No matching same-layer pair and launch geometry. Inspect $log" }
$hits | Select-Object -First 3 | ForEach-Object { Write-Host $_.Line }
Write-Host "CONFIRMED: matched launch and same-layer tensor names in this run. Log: $log"
