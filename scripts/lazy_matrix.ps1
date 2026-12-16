# Whole-budget page reservation vs lazy pages with preemption, at several KV pool sizes
# (chunked prefill on for both): throughput, rows per step, preemptions, latency, and how
# many outputs match the unconstrained reservation run's.
#   pwsh scripts/lazy_matrix.ps1 [prompts=data\decode24.txt] [runs=3] [pools="0,192,128,96"] [chunk=256]
param([string]$prompts = "data\decode24.txt", [int]$runs = 3, [string]$pools = "0,192,128,96", [int]$chunk = 256)
$exe = ".\build\Release\llama_inference.exe"
$env:LLAMA_CHUNK = "$chunk"
$ref = $null
"{0,5} {1,5} {2,8} {3,6} {4,8} {5,9} {6,9} {7,9} {8,8} {9,6}" -f "pool", "lazy", "tok/s", "rows", "preempt", "recompute", "TTFT med", "gap p99", "gap max", "same"
for ($r = 0; $r -lt $runs; $r++) {
    foreach ($p in $pools.Split(",")) {
        foreach ($lazy in "0", "1") {
            $env:LLAMA_LAZY_PAGES = $lazy
            $a = @("models\Llama-3.2-1B", "@$prompts", "1024", "8")
            if ([int]$p -gt 0) { $a += $p }
            $o = & $exe @a 2>&1 | Out-String
            $lat = [regex]::Match($o, "TTFT median ([0-9.]+) ms, max ([0-9.]+) ms; token gap median ([0-9.]+) ms, p99 ([0-9.]+) ms, max ([0-9.]+) ms")
            if (-not $lat.Success) { "$p $lazy FAILED"; continue }
            $tps = [regex]::Match($o, "(?m)^Total:.*= ([0-9.]+) tok/s").Groups[1].Value
            $rows = [regex]::Match($o, "(?m)^Decode:.*, ([0-9.]+) rows per step").Groups[1].Value
            $pre = [regex]::Match($o, "(?m)^Preempt:\s+([0-9]+) preemptions, ([0-9]+) tokens")
            $np = if ($pre.Success) { $pre.Groups[1].Value } else { "0" }
            $nr = if ($pre.Success) { $pre.Groups[2].Value } else { "0" }
            $outs = [regex]::Split($o.Substring(0, $o.IndexOf("=== Performance")), "(?m)^--- \[") | Select-Object -Skip 1
            if (-not $ref -and [int]$p -eq 0 -and $lazy -eq "0") { $ref = $outs }
            $same = 0
            if ($ref) { for ($i = 0; $i -lt $outs.Count; $i++) { if ($outs[$i] -eq $ref[$i]) { $same++ } } }
            $g = $lat.Groups
            "{0,5} {1,5} {2,8} {3,6} {4,8} {5,9} {6,9} {7,9} {8,8} {9,6}" -f $p, $lazy, $tps, $rows, $np, $nr, $g[1].Value, $g[4].Value, $g[5].Value, "$same/$($outs.Count)"
        }
    }
}
Remove-Item Env:LLAMA_CHUNK, Env:LLAMA_LAZY_PAGES -ErrorAction SilentlyContinue
