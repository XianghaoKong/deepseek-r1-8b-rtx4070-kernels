$ErrorActionPreference = 'Stop'
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = & $vswhere -latest -products '*' -version '[17.0,18.0)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'Visual Studio 2022 C++ Build Tools are required.' }
& "$vs/Common7/Tools/Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$cuda = $env:CUDA_PATH
if (!$cuda -or !(Test-Path "$cuda/bin/nvcc.exe")) { throw 'Set CUDA_PATH to the CUDA Toolkit installation.' }
$env:Path = "$cuda/bin;$cuda/bin/x64;$env:Path"
$nvml = Join-Path $PSScriptRoot '../work/r1-fusion-b12734/nvml-dev-13.5.37/cuda_nvml_dev-windows-x86_64-13.5.37-archive/include'
if (Test-Path "$nvml/nvml.h") { $env:INCLUDE = "$((Resolve-Path $nvml).Path);$env:INCLUDE" }
