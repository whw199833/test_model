# End-to-end smoke test on the Windows RTX 3060 box:
#   synthetic 1-min bars -> megatron_ts/preprocessing.py -> train_ts.py (mlp, then transformer)
# Usage (from anywhere):
#   powershell -ExecutionPolicy Bypass -File src\test\run_windows.ps1 [-Python D:\venvs\ffm\Scripts\python.exe] [-DataRoot D:\ffm_data] [-Iters 2000]
param(
    [string]$Python   = 'D:\venvs\ffm\Scripts\python.exe',
    [string]$DataRoot = 'D:\ffm_data',
    [int]$Symbols = 50,
    [int]$Days = 250,
    [int]$Iters = 2000,
    [switch]$SkipData
)
$ErrorActionPreference = 'Stop'
$Here = $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
function Run($argList) {
    Write-Host ">> $Python $($argList -join ' ')" -ForegroundColor Cyan
    & $Python @argList
    if ($LASTEXITCODE -ne 0) { throw "command failed ($LASTEXITCODE)" }
}

if (-not $SkipData) {
    Run @("$Here\make_synthetic_bars.py", '--out', "$DataRoot\bars", '--symbols', $Symbols, '--days', $Days)
    # 240 bars/day, 8-bar patches (30 patches/day), 32-patch context, cumulative intraday targets
    Run @("$Here\megatron_ts\preprocessing.py", '--data-dir', "$DataRoot\bars", '--out-dir', "$DataRoot\tensors",
          '--time-units-per-day', '240', '--patch-len', '8', '--context-len', '32', '--window-stride', '8',
          '--horizons', '1,5,15,30', '--horizon-unit', 'time_units', '--target-mode', 'cumulative',
          '--no-allow-overnight-targets')
}
Push-Location $Here
try {
    Run @('train_ts.py', '--data', "$DataRoot\tensors", '--model', 'mlp', '--iters', $Iters)
    Run @('train_ts.py', '--data', "$DataRoot\tensors", '--model', 'transformer', '--layers', '4', '--iters', $Iters)
} finally { Pop-Location }
