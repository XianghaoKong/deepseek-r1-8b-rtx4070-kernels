param([ValidateSet('Speed','Shape','Trace','Counters')][string]$Task='Speed',[int[]]$Lengths=@(512,2048,4096,8192),[switch]$EagerCounters)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$data=New-Item -ItemType Directory -Force "$root\data"
$bin=(Resolve-Path "$root\bin").Path
$cuda=$env:CUDA_PATH
$env:Path="$bin;$cuda\bin;$cuda\bin\x64;$env:Path"
$modelDir = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $env:USERPROFILE '.ollama/models' }
$model = Join-Path $modelDir 'blobs/sha256-e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d'
$doc=(Resolve-Path "$root\..\r1-fusion-b12734\llama.cpp\tools\server\README.md").Path
$exe="$bin\measure.exe"
Remove-Item Env:GGML_CUDA_DISABLE_GRAPHS -ErrorAction SilentlyContinue
if($Task -eq 'Speed' -or $Task -eq 'Shape'){
    $prefix=Join-Path $data ($Task.ToLowerInvariant())
    & $exe $model $doc $prefix $Task.ToLowerInvariant() 0 > "$prefix-progress.log" 2> "$prefix-backend.log"
    if($LASTEXITCODE){Get-Content "$prefix-backend.log" -Tail 10;throw "$Task failed"}
}elseif($Task -eq 'Trace'){
    $nsys=(Get-Command nsys.exe).Source
    foreach($n in $Lengths){
        $prefix=Join-Path $data "trace-$n"
        & $nsys profile --trace=cuda --sample=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true "--output=$prefix" $exe $model $doc $prefix trace $n *> "$prefix-profiler.log"
        if($LASTEXITCODE){Get-Content "$prefix-profiler.log" -Tail 12;throw "nsys failed for $n"}
        & $nsys export --type=sqlite --force-overwrite=true "--output=$prefix.sqlite" "$prefix.nsys-rep" *> "$prefix-export.log"
        if($LASTEXITCODE){Get-Content "$prefix-export.log" -Tail 8;throw "nsys export failed for $n"}
    }
}else{
    $ncu=(Get-Command ncu.exe -ErrorAction Stop).Source
    $metrics='gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_op_read_hit_rate.pct,lts__t_sectors_op_read.sum,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed'
    if($EagerCounters){$env:GGML_CUDA_DISABLE_GRAPHS='1'}
    foreach($n in $Lengths){
        $prefix=Join-Path $data "ncu-$n"
        & $ncu --replay-mode application --app-replay-mode strict --profile-from-start off --cache-control none --clock-control none --graph-profiling node --kernel-name-base function --kernel-name 'regex:flash_attn_ext_vec|flash_attn_combine_results' --launch-skip 34 --launch-count 6 --metrics $metrics --force-overwrite --export $prefix $exe $model $doc $prefix counters $n *> "$prefix-profiler.log"
        if($LASTEXITCODE){Get-Content "$prefix-profiler.log" -Tail 14;throw "ncu failed for $n"}
        $report=@(Get-ChildItem -Path "$prefix.ncu-rep*" -File)
        if($report.Count -ne 1){Get-Content "$prefix-profiler.log" -Tail 10;throw "ncu report missing for $n"}
        & $ncu --import $report[0].FullName --page raw --csv --print-units base > "$prefix-raw.csv"
        if($LASTEXITCODE){throw "ncu export failed for $n"}
    }
}
