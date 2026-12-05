param(
    [Parameter(Mandatory,Position=0)]
    [ValidateSet('Check','A','B','ProfileA','ProfileB')]
    [string]$Step
)
$ErrorActionPreference='Stop'
$bin=(Resolve-Path "$PSScriptRoot\..\..\work\warp-ab\bin\llama-completion.exe").Path
$modelDir = if ($env:OLLAMA_MODELS) { $env:OLLAMA_MODELS } else { Join-Path $env:USERPROFILE '.ollama/models' }
$model=(Resolve-Path (Join-Path $modelDir 'blobs/sha256-e6a7edc1a4d7d9b2de136a221a57336b76316cfe53a252aeba814496c5ae439d')).Path
$folder=New-Item -ItemType Directory (Join-Path $PSScriptRoot ("runs\{0}-{1}-{2}" -f (Get-Date -Format yyyyMMdd-HHmmss-fff),$Step,$PID)) -Force
$baseArgs=@('-m',$model,'-ngl','99','-c','4096','--temp','0','--seed','1','--ignore-eos','-no-cnv','--no-warmup','-p','Hello')
$oldMode=$env:R1_WARP_AB
$oldGraphs=$env:GGML_CUDA_DISABLE_GRAPHS
$oldPath=$env:Path
function Get-Median([double[]]$Values) {
    $sorted=@($Values | Sort-Object)
    $n=$sorted.Count
    return ($sorted[[int][Math]::Floor(($n-1)/2)] + $sorted[[int][Math]::Floor($n/2)])/2
}
try {
    $cuda='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin'
    $env:Path="$cuda;$cuda\x64;$env:Path"
    $env:R1_WARP_AB=if ($Step -eq 'Check') {'C'} else {$Step.Substring($Step.Length-1)}
    $profile=$Step.StartsWith('Profile')
    if ($profile -or $Step -eq 'Check') { $env:GGML_CUDA_DISABLE_GRAPHS='1' }
    else { Remove-Item Env:GGML_CUDA_DISABLE_GRAPHS -ErrorAction SilentlyContinue }
    Write-Host "Step $Step. Output: $($folder.FullName)"
    if ($profile) {
        $ncu=(Get-Command ncu.exe -ErrorAction SilentlyContinue).Source
        if (!$ncu) { $ncu=(Get-ChildItem "$env:ProgramFiles\NVIDIA Corporation\Nsight Compute 2026.4.0" -Recurse -Filter ncu.exe | Select-Object -First 1).FullName }
        if (!$ncu) { throw 'ncu.exe not found' }
        $last=if ($Step -eq 'ProfileB') {'(true|1)'} else {'(false|0)'}
        $filter='regex:mul_mat_vec_q<([^,]*\))?12,\s*(\(int\))?1,\s*(\(bool\))?(true|1),\s*(\(bool\))?(false|0),\s*(\(bool\))?(false|0),\s*(\(bool\))?'+$last+'>'
        $metrics='gpu__time_duration.sum,dram__bytes.sum.per_second,dram__throughput.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_barrier_per_warp_active.pct,launch__shared_mem_per_block_static'
        $report=Join-Path $folder.FullName $Step
        & $ncu --kernel-name-base demangled --kernel-name $filter --launch-count 8 --cache-control all --metrics $metrics -o $report $bin @baseArgs -n 2
        if ($LASTEXITCODE) { throw "ncu exited with code $LASTEXITCODE" }
        $file=Get-ChildItem $folder.FullName -Filter '*.ncu-rep*' | Select-Object -First 1
        if (!$file) { throw 'No matching kernel report. Inspect the ncu messages above.' }
        $raw=& $ncu --import $file.FullName --page raw --csv --print-units base
        if ($LASTEXITCODE) { throw 'Could not read the report' }
        $raw | Set-Content (Join-Path $folder.FullName 'raw.csv') -Encoding utf8
        $grid=if ($Step -eq 'ProfileB') {'(3072, 1, 1)'} else {'(12288, 1, 1)'}
        $target=@($raw | ConvertFrom-Csv | Where-Object { $_.'Grid Size' -eq $grid })
        if (!$target.Count) { throw "Target grid $grid missing from report, do not compare unmatched kernels." }
        $target | Select-Object ID,'Grid Size','Block Size','gpu__time_duration.sum','dram__bytes.sum.per_second','smsp__warp_issue_stalled_barrier_per_warp_active.pct' | Format-Table
        Write-Host "Open in Nsight Compute: $($file.FullName)"
        return
    }
    $tokens=if ($Step -eq 'Check') {8} else {128}
    $log=Join-Path $folder.FullName 'runner.log'
    $stdout=Join-Path $folder.FullName 'generated.txt'
    $quoted=@(($baseArgs+@('-n',"$tokens")) | ForEach-Object { '"'+$_+'"' })
    $proc=Start-Process $bin -ArgumentList $quoted -WindowStyle Hidden -Wait -PassThru -RedirectStandardError $log -RedirectStandardOutput $stdout
    if ($proc.ExitCode) { Get-Content $log -Tail 10; throw "Runner exited with code $($proc.ExitCode)" }
    $lines=Get-Content $log
    if ($Step -eq 'Check') {
        $checks=@($lines | Where-Object { $_ -like '[[]check],*' } | ConvertFrom-Csv -Header Tag,Index,Layer,Rows,Failed,MaxAbs,SumSquared)
        $pairs=@($lines | Where-Object { $_ -like '[[]timing],*' } | ConvertFrom-Csv -Header Tag,Index,Layer,Pair,A_us,B_us)
        if ($checks.Count -ne 96 -or $pairs.Count -ne 72) { throw "Incomplete run: $($checks.Count) checks, $($pairs.Count) timing pairs" }
        $checks | Select-Object -Property * -ExcludeProperty Tag | Export-Csv (Join-Path $folder.FullName 'checks.csv') -NoTypeInformation
        $pairs | Select-Object -Property * -ExcludeProperty Tag | Export-Csv (Join-Path $folder.FullName 'timings.csv') -NoTypeInformation
        $failed=($checks | Measure-Object Failed -Sum).Sum
        $rows=($checks | Measure-Object Rows -Sum).Sum
        $worst=($checks | ForEach-Object { [double]$_.MaxAbs } | Measure-Object -Maximum).Maximum
        Write-Host "Checked values: $rows    Outside tolerance: $failed    Maximum absolute difference: $worst"
        if ($failed) { throw 'A/B numerical check failed' }
        $a=Get-Median @($pairs | ForEach-Object { [double]$_.A_us })
        $b=Get-Median @($pairs | ForEach-Object { [double]$_.B_us })
        Write-Host ('Median kernel time: A {0:F2} us, B {1:F2} us. B time change: {2:+0.00;-0.00;0.00}%' -f $a,$b,(100*($b/$a-1)))
    } else {
        $evalLine=$lines | Where-Object { $_ -match 'common_perf_print:\s+eval time\s*=' } | Select-Object -Last 1
        if (!$evalLine) { throw "Missing decode timing in $log" }
        Write-Host "$Step  $evalLine"
        Write-Host "Generated text SHA256: $((Get-FileHash $stdout).Hash)"
    }
} finally {
    $env:R1_WARP_AB=$oldMode
    $env:GGML_CUDA_DISABLE_GRAPHS=$oldGraphs
    $env:Path=$oldPath
}
