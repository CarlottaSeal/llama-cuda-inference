# Prompt-lookup decoding vs plain greedy decode on single prompts: decode tok/s, draft
# acceptance, tokens per verify step, and whether the text matches the plain run's.
#   pwsh scripts/lookup_bench.ps1 [prompts="data\lookup\*.txt"] [tokens=400] [ks="0,2,4,7"] [runs=3]
param([string]$prompts = "data\lookup\*.txt", [int]$tokens = 400, [string]$ks = "0,2,4,7", [int]$runs = 3)
$exe = ".\build\Release\llama_inference.exe"
function Get-Gen($o) { $i = $o.IndexOf("--- Generating"); $j = $o.IndexOf("=== Performance"); $o.Substring($i, $j - $i) }
"{0,-10} {1,3} {2,8} {3,8} {4,9} {5,6} {6,5}" -f "prompt", "k", "tok/s", "accept", "tok/step", "gen", "same"
foreach ($f in Get-ChildItem $prompts) {
    $text = [IO.File]::ReadAllText($f.FullName)
    $ref = $null
    for ($r = 0; $r -lt $runs; $r++) {
        foreach ($k in $ks.Split(",")) {
            if ([int]$k -gt 0) { $env:LLAMA_LOOKUP = $k } else { Remove-Item Env:LLAMA_LOOKUP -ErrorAction SilentlyContinue }
            $o = & $exe models\Llama-3.2-1B $text $tokens 2>&1 | Out-String
            $d = [regex]::Match($o, "(?m)^Decode:\s+([0-9]+) tokens in [0-9.]+ ms = ([0-9.]+) tok/s")
            $l = [regex]::Match($o, "(?m)^Lookup:.*\(([0-9]+)%\), ([0-9.]+) tokens per step")
            $gen = Get-Gen $o
            if ($k -eq "0" -and -not $ref) { $ref = $gen }
            $acc = if ($l.Success) { "$($l.Groups[1].Value)%" } else { "" }
            $tps = if ($l.Success) { $l.Groups[2].Value } else { "" }
            "{0,-10} {1,3} {2,8} {3,8} {4,9} {5,6} {6,5}" -f $f.BaseName, $k, $d.Groups[2].Value, $acc, $tps, $d.Groups[1].Value, ($gen -eq $ref)
        }
    }
}
Remove-Item Env:LLAMA_LOOKUP -ErrorAction SilentlyContinue
