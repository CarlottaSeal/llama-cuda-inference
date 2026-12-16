# Chunked prefill vs whole-prompt prefill on one prompts file: throughput, first-token time,
# gaps between a sequence's tokens, and how many outputs match the whole-prompt run's.
#   pwsh scripts/chunk_matrix.ps1 [prompts=data\mixed24.txt] [runs=3] [chunks="0,128,256,512,1024"]
param([string]$prompts = "data\mixed24.txt", [int]$runs = 3, [string]$chunks = "0,128,256,512,1024")
$exe = ".\build\Release\llama_inference.exe"
$ref = $null
"{0,6} {1,8} {2,10} {3,10} {4,9} {5,9} {6,8} {7,6}" -f "chunk", "tok/s", "TTFT med", "TTFT max", "gap p50", "gap p99", "gap max", "same"
for ($r = 0; $r -lt $runs; $r++) {
    foreach ($c in $chunks.Split(",")) {
        if ([int]$c -gt 0) { $env:LLAMA_CHUNK = $c } else { Remove-Item Env:LLAMA_CHUNK -ErrorAction SilentlyContinue }
        $o = & $exe models\Llama-3.2-1B "@$prompts" 256 8 2>&1 | Out-String
        $lat = [regex]::Match($o, "TTFT median ([0-9.]+) ms, max ([0-9.]+) ms; token gap median ([0-9.]+) ms, p99 ([0-9.]+) ms, max ([0-9.]+) ms")
        $tps = [regex]::Match($o, "(?m)^Total:.*= ([0-9.]+) tok/s").Groups[1].Value
        if (-not $lat.Success) { "$c FAILED"; continue }
        $outs = [regex]::Split($o.Substring(0, $o.IndexOf("=== Performance")), "(?m)^--- \[") | Select-Object -Skip 1
        if ([int]$c -eq 0 -and -not $ref) { $ref = $outs }
        $same = 0
        if ($ref) { for ($i = 0; $i -lt $outs.Count; $i++) { if ($outs[$i] -eq $ref[$i]) { $same++ } } }
        $g = $lat.Groups
        "{0,6} {1,8} {2,10} {3,10} {4,9} {5,9} {6,8} {7,6}" -f $c, $tps, $g[1].Value, $g[2].Value, $g[3].Value, $g[4].Value, $g[5].Value, "$same/$($outs.Count)"
    }
}
Remove-Item Env:LLAMA_CHUNK -ErrorAction SilentlyContinue
