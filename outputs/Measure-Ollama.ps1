# Client-observed stream latency, plus Ollama's server-side generation metrics.
# No external modules. Does not print or save model text or thinking text.
# Run in PowerShell. Start Ollama separately before using this script.
[CmdletBinding()]
param(
    [string]$Model = 'deepseek-r1:8b',
    [string]$Prompt = 'Explain the difference between CPU and GPU in about 150 words.',
    [string]$BaseUrl = 'http://127.0.0.1:11434',
    [ValidateRange(1, 100)][int]$Repeat = 1,
    [ValidateRange(128, 131072)][int]$Context = 4096,
    [ValidateRange(1, 32768)][int]$MaxTokens = 1024,
    [switch]$Warmup
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Net.Http
$handler = [System.Net.Http.HttpClientHandler]::new()
$handler.UseProxy = $false
$client = [System.Net.Http.HttpClient]::new($handler)
$client.Timeout = [TimeSpan]::FromMinutes(30)

function Round-Metric($Value) {
    if ($null -ne $Value) { [Math]::Round([double]$Value, 3) }
}

function Measure-Request([string]$Text, [int]$Limit, [string]$Label) {
    $body = @{
        model = $Model; prompt = $Text; stream = $true; keep_alive = '10m'
        options = @{ num_ctx = $Context; num_predict = $Limit; temperature = 0; seed = 42 }
    } | ConvertTo-Json -Depth 5 -Compress
    $request = [System.Net.Http.HttpRequestMessage]::new(
        [System.Net.Http.HttpMethod]::Post, ($BaseUrl.TrimEnd('/') + '/api/generate'))
    $request.Content = [System.Net.Http.StringContent]::new($body, [Text.Encoding]::UTF8, 'application/json')
    $reply = $null; $reader = $null
    $first = $null; $firstThinking = $null; $firstAnswer = $null; $last = $null
    $final = $null; $chunks = 0
    $timer = [Diagnostics.Stopwatch]::StartNew()
    try {
        $reply = $client.SendAsync($request, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
        if (-not $reply.IsSuccessStatusCode) {
            throw ('HTTP {0}: {1}' -f [int]$reply.StatusCode, $reply.Content.ReadAsStringAsync().GetAwaiter().GetResult())
        }
        $reader = [IO.StreamReader]::new($reply.Content.ReadAsStreamAsync().GetAwaiter().GetResult(), [Text.Encoding]::UTF8)
        while ($null -ne ($line = $reader.ReadLine())) {
            $arrival = $timer.Elapsed.TotalMilliseconds
            if ([string]::IsNullOrWhiteSpace($line)) { continue }
            $event = $line | ConvertFrom-Json
            if ($event.error) { throw $event.error }
            $hasThinking = ([string]$event.thinking).Length -gt 0
            $hasAnswer = ([string]$event.response).Length -gt 0
            if ($hasThinking -and $null -eq $firstThinking) { $firstThinking = $arrival }
            if ($hasAnswer -and $null -eq $firstAnswer) { $firstAnswer = $arrival }
            if ($hasThinking -or $hasAnswer) {
                if ($null -eq $first) { $first = $arrival }
                $last = $arrival
                $chunks++
            }
            if ($event.done) { $final = $event; break }
        }
        $timer.Stop()
        if ($null -eq $final) { throw 'Stream ended without a final done event.' }
        $count = [int]$final.eval_count
        $decodeMs = [double]$final.eval_duration / 1e6
        $approxTpot = $null; $serverMs = $null; $serverRate = $null
        if ($count -gt 1 -and $null -ne $first -and $chunks -gt 1) {
            # Approximation only: content chunks do not necessarily map 1:1 to tokens.
            # eval_count may also include special tokens not visible in content chunks.
            $approxTpot = ($last - $first) / ($count - 1)
        }
        if ($count -gt 0) { $serverMs = $decodeMs / $count }
        if ($decodeMs -gt 0) { $serverRate = $count * 1000 / $decodeMs }
        [pscustomobject][ordered]@{
            Run = $Label; Model = $final.model
            TTFT_content_ms = Round-Metric $first
            First_thinking_ms = Round-Metric $firstThinking
            First_answer_ms = Round-Metric $firstAnswer
            TPOT_client_approx_ms = Round-Metric $approxTpot
            Server_decode_ms_per_token = Round-Metric $serverMs
            Server_decode_tokens_per_s = Round-Metric $serverRate
            Client_total_ms = Round-Metric $timer.Elapsed.TotalMilliseconds
            Server_total_ms = Round-Metric ([double]$final.total_duration / 1e6)
            Load_ms = Round-Metric ([double]$final.load_duration / 1e6)
            Prefill_ms = Round-Metric ([double]$final.prompt_eval_duration / 1e6)
            Prompt_tokens = $final.prompt_eval_count
            Prompt_cached_tokens = $final.prompt_eval_cached_count
            Output_tokens = $count; Content_chunks = $chunks
            Done_reason = $final.done_reason
        }
    } finally {
        if ($reader) { $reader.Dispose() }
        if ($reply) { $reply.Dispose() }
        $request.Dispose()
    }
}

try {
    if ($Warmup) {
        Write-Host 'Warming up (excluded from results)...'
        $null = Measure-Request 'Say hello.' 32 'warmup'
    }
    for ($i = 1; $i -le $Repeat; $i++) {
        Measure-Request $Prompt $MaxTokens ([string]$i)
    }
} finally { $client.Dispose() }
