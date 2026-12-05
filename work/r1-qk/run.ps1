param([ValidateSet('Audit','Speed','Quality','Trace')][string]$Task='Audit')
$ErrorActionPreference='Stop'
$cuda=$env:CUDA_PATH
$env:Path="$cuda\bin;$cuda\bin\x64;$env:Path"
$pdir=$PSScriptRoot
$modelDir = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $env:USERPROFILE '.ollama/models' }
$model = Join-Path $modelDir 'blobs/sha256-e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d'
$out=New-Item -ItemType Directory -Force "$pdir\data"
$exe="$pdir\bin\replay.exe"
function Replay($Mode,$Kind,$Name) {
    $env:R1_QK_MODE=$Mode
    $proc=Start-Process $exe -ArgumentList @(('"'+$model+'"'),$Kind,('"'+$out.FullName+'"'),$Name) -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput "$out\$Name.stdout" -RedirectStandardError "$out\$Name.log"
    if($proc.ExitCode){Get-Content "$out\$Name.log" -Tail 12; throw "Failed at $Name ($($proc.ExitCode))"}
}
Remove-Item Env:GGML_CUDA_DISABLE_GRAPHS -ErrorAction SilentlyContinue
if($Task -eq 'Audit') {
    if(!(Test-Path "$out\tokens.bin")){Replay A record record}
    $env:GGML_CUDA_DISABLE_GRAPHS='1'
    Replay D check auditA
    Replay E check auditB
    & node "$pdir\audit.cjs"
    if($LASTEXITCODE){throw 'Live tensor audit failed'}
} elseif($Task -eq 'Quality') {
    Replay A record record
    Replay A validate repeat
    Replay P validate placement
    Replay B validate shared
} elseif($Task -eq 'Speed') {
    foreach($m in 'A','P','B'){Replay $m perf "warm$m"}
    $orders=@('APB','BPA','PBA','ABP','BAP','PAB','PAB','BAP','ABP','PBA','BPA','APB')
    for($r=0;$r -lt $orders.Length;$r++){
        foreach($m in $orders[$r].ToCharArray()){Replay ([string]$m) perf ('speed-{0:D2}-{1}' -f $r,$m)}
    }
} else {
    $nsys=(Get-Command nsys.exe).Source
    foreach($mode in 'A','B'){
        $env:R1_QK_MODE=$mode
        $target="$out\trace-$mode"
        & $nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --force-overwrite=true "--output=$target" $exe $model trace $out.FullName "traced-$mode" *> "$target-profiler.log"
        if($LASTEXITCODE){Get-Content "$target-profiler.log" -Tail 15;throw 'Nsight profile failed'}
        & $nsys export --type=sqlite --force-overwrite=true "--output=$target.sqlite" "$target.nsys-rep" *> "$target-export.log"
        if($LASTEXITCODE){Get-Content "$target-export.log" -Tail 10;throw 'Nsight SQLite export failed'}
    }
}
