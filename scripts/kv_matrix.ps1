# Decode speed with the engine's own FP16 cache vs kv-cache-lab's pools (LLAMA_KV), over
# context length and rows, using data/p<L>_<rows>.txt from scripts/long_prompts.py.
#   pwsh scripts/kv_matrix.ps1 [runs=2]
param([int]$runs = 2)
$exe = ".\build\Release\llama_inference.exe"
"{0,6} {1,4} {2,7} {3,9} {4,9} {5,9}" -f "ctx", "rows", "kv", "steps/s", "tok/s", "KV MB"
foreach ($L in 4000, 16000, 32000) {
    foreach ($rows in 1, 8) {
        foreach ($f in "native", "fp16", "int8", "kivi4") {
            if ($f -eq "native") { Remove-Item Env:LLAMA_KV -ErrorAction SilentlyContinue } else { $env:LLAMA_KV = $f }
            for ($r = 0; $r -lt $runs; $r++) {
                $o = & $exe models\Llama-3.2-1B "@data\p${L}_${rows}.txt" 128 $rows 2>&1 | Out-String
                $sps = [regex]::Match($o, "= ([0-9.]+) steps/s").Groups[1].Value
                $mb = [regex]::Match($o, "positions each\), ([0-9.]+) MB").Groups[1].Value
                if (-not $sps) { "$L $rows $f FAILED"; $o | Select-String "error|Error" ; continue }
                "{0,6} {1,4} {2,7} {3,9} {4,9:F0} {5,9}" -f $L, $rows, $f, $sps, ([double]$sps * $rows), $mb
            }
        }
    }
}
Remove-Item Env:LLAMA_KV -ErrorAction SilentlyContinue
