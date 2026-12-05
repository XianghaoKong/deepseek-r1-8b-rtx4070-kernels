# Compare the captured DRAM traffic with one pass over two Q4_K FFN weights.
param([string]$Report)
$ErrorActionPreference = 'Stop'
if ($Report) {
    $ncuPath = (Get-Command ncu.exe -ErrorAction Stop).Source
    $raw = & $ncuPath --import $Report --page raw --csv --print-units base
    if ($LASTEXITCODE) { throw "Cannot import $Report" }
    $rows = @($raw | ConvertFrom-Csv)
    if ($rows[0].'gpu__time_duration.sum' -ne 'ns' -or $rows[0].'dram__bytes.sum.per_second' -ne 'byte/s') {
        throw 'Expected base units ns and byte/s'
    }
} else {
    $rows = Import-Csv -LiteralPath "$PSScriptRoot/R1-warp-ab/matvec-counters.csv"
}
$duration = 'gpu__time_duration.sum'
$throughput = 'dram__bytes.sum.per_second'
$selected = @($rows | Where-Object {
    $_.'Kernel Name' -like 'void mul_mat_vec_q<12, 1, 1, 0, 0>*' -and
    $_.'Grid Size' -eq '(12288, 1, 1)'
})
if (-not $selected.Count) { throw 'No matching Q4_K kernel at grid (12288, 1, 1).' }
$weightBytes = 2 * 4096 * 12288 / 256 * 144
$culture = [Globalization.CultureInfo]::InvariantCulture
foreach ($row in $selected) {
    $ns = [double]::Parse($row.$duration, $culture)
    $bytesPerSecond = [double]::Parse($row.$throughput, $culture)
    $trafficBytes = $bytesPerSecond * ($ns / 1e9)
    [pscustomobject]@{
        ID = $row.ID
        Time_us = [math]::Round($ns / 1000, 3)
        DRAM_GBps = [math]::Round($bytesPerSecond / 1e9, 3)
        Weight_MB = [math]::Round($weightBytes / 1e6, 3)
        DRAM_RW_MB = [math]::Round($trafficBytes / 1e6, 3)
        Delta_pct = [math]::Round(100 * ($trafficBytes / $weightBytes - 1), 2)
    }
}
