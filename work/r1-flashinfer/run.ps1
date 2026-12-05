param([ValidateSet('Check','Quality','Speed')][string]$Task='Check')
$ErrorActionPreference='Stop'
$cuda=$env:CUDA_PATH
$env:Path="$cuda\bin;$cuda\bin\x64;$env:Path"
$pdir=$PSScriptRoot
$modelDir = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $env:USERPROFILE '.ollama/models' }
$model = Join-Path $modelDir 'blobs/sha256-e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d'
$out=New-Item -ItemType Directory -Force "$pdir\verified"
function Replay($Mode,$Kind,$Name) {
  $env:R1_NORM_MODE=$Mode
  $p=Start-Process "$pdir\bin-verified\replay.exe" -ArgumentList @(('"'+$model+'"'),$Kind,('"'+$out.FullName+'"'),$Name) -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput "$out\$Name.stdout" -RedirectStandardError "$out\$Name.log"
  if($p.ExitCode) {Get-Content "$out\$Name.log" -Tail 14; throw "Replay $Name failed: $($p.ExitCode)"}
}
if($Task -eq 'Check') {
  $env:GGML_CUDA_DISABLE_GRAPHS='1'
  Replay C check check
} else {
  Remove-Item Env:GGML_CUDA_DISABLE_GRAPHS -ErrorAction SilentlyContinue
  if($Task -eq 'Quality') {
    Replay A record record
    Replay A validate repeat
    Replay F validate stock
    Replay M validate localorder
  } else {
    if(!(Test-Path "$out\tokens.bin")){throw 'Missing baseline token replay'}
    # Balanced A/B order. Warm each variant once; identical continuations for all calls.
    Replay A perf warmA
    Replay F perf warmF
    Replay M perf warmM
    $orders=@('AFM','MFA','FMA','AMF','MAF','FAM')
    for($i=0;$i -lt $orders.Length;$i++) {
      foreach($variant in $orders[$i].ToCharArray()) {Replay ([string]$variant) perf ('speed-{0:D2}-{1}' -f $i,$variant)}
    }
  }
}
