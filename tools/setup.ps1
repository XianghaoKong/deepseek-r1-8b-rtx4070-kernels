[CmdletBinding()]
param([switch]$SourcesOnly, [switch]$WithFlashInfer, [switch]$WithSass)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/..").Path
$cfg = Get-Content -LiteralPath "$root/configs/environment.json" -Raw | ConvertFrom-Json

function Get-PinnedSource($spec, [string]$destination) {
    if (!(Test-Path -LiteralPath "$destination/.git")) {
        New-Item -ItemType Directory -Force (Split-Path -Parent $destination) | Out-Null
        & git -c core.longpaths=true -c core.autocrlf=true clone --config core.longpaths=true --config core.autocrlf=true --depth 1 --branch $spec.tag $spec.url $destination
        if ($LASTEXITCODE) { throw "Cannot fetch $($spec.url)" }
    }
    $revision = & git -C $destination rev-parse HEAD
    if ($LASTEXITCODE -or $revision -ne $spec.commit) { throw "Expected $($spec.commit) in $destination" }
}

$llama = "$root/work/r1-fusion-b12734/llama.cpp"
Get-PinnedSource $cfg.llama_cpp $llama
$corpus = Get-FileHash -Algorithm SHA256 -LiteralPath "$llama/tools/server/README.md"
if ($corpus.Hash -ne $cfg.context_corpus_sha256_crlf) {
    throw 'The benchmark reads the CRLF checkout of tools/server/README.md. Restore it in the pinned checkout with core.autocrlf=true.'
}
if ($WithFlashInfer) { Get-PinnedSource $cfg.flashinfer "$root/work/r1-flashinfer/flashinfer" }
if ($WithSass) {
    foreach ($entry in $cfg.sass_tools.PSObject.Properties) {
        $tool = $entry.Name
        $archive = "$tool-windows-x86_64-13.5.37-archive"
        $base = "$root/work/r1-flashinfer"
        if (Test-Path "$base/$archive/bin") { continue }
        $zip = "$base/$tool.zip"
        Invoke-WebRequest -Uri "https://developer.download.nvidia.com/compute/cuda/redist/$tool/windows-x86_64/$archive.zip" -OutFile $zip
        if ((Get-FileHash -LiteralPath $zip).Hash -ne $entry.Value) { throw "Unexpected checksum for $tool" }
        Expand-Archive -LiteralPath $zip -DestinationPath $base -Force
    }
}
if ($SourcesOnly) { return }
$cache = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $env:USERPROFILE '.ollama/models' }
$manifest = Get-Content -LiteralPath "$cache/manifests/registry.ollama.ai/library/deepseek-r1/8b" -Raw | ConvertFrom-Json
$weight = @($manifest.layers | Where-Object mediaType -eq 'application/vnd.ollama.image.model')
if ($weight.Count -ne 1 -or $weight[0].digest -ne "sha256:$($cfg.ollama_model_sha256)") { throw 'Use the pinned model in configs/ollama-manifest.json.' }
& "$root/outputs/Confirm-R1-Fusion.ps1"
