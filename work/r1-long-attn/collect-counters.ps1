$ErrorActionPreference='Stop'
$dir=$PSScriptRoot
$data=Join-Path $dir 'data'
$status=Join-Path $data 'counter-status.txt'
try {
    foreach($length in 2048,8192,512,4096){
        Set-Content -LiteralPath $status -Value "Collecting $length"
        try{
            & "$dir\run.ps1" Counters -Lengths $length
            Set-Content "$data\counter-mode-$length.txt" 'CUDA graphs, application replay'
        }catch{
            $log=Join-Path $data "ncu-$length-profiler.log"
            if(!(Test-Path $log) -or (Select-String -Path $log -Pattern 'ERR_NVGPUCTRPERM')){throw}
            Copy-Item -LiteralPath $log -Destination "$data\ncu-$length-graph-attempt.log" -Force
            & "$dir\run.ps1" Counters -Lengths $length -EagerCounters
            Set-Content "$data\counter-mode-$length.txt" 'CUDA graph disabled for counters, application replay'
        }
    }
    Set-Content -LiteralPath $status -Value 'Completed'
}catch{
    Set-Content -LiteralPath $status -Value "Failed: $($_.Exception.Message)"
    exit 1
}
