# ===========================================================================
#  FINISH ALL - one shot at every remaining compute step.
#
#  1. Trains whatever is still missing from the v2 benchmark (the 6 baselines
#     are already cached, so in practice: Fusion, then Fusion-NoGate).
#  2. Rebuilds the comparison table, bar chart, radar chart and both ablations
#     from the cached predictions.
#  3. Regenerates the paper-ready LaTeX tables and copies every figure into
#     paper\report_build\generated\.
#
#  Resumable AND self-retrying: each model's test predictions are cached the
#  moment it finishes, so a crash costs only the model that was in flight.
#  This script retries by itself, which covers the three failures seen so far
#  (DLL-teardown fault, transient CUDA OOM from other GPU apps, window close).
# ===========================================================================
$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$py = "C:\Users\USERAS\AppData\Local\Programs\Python\Python310\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
if ([string]::IsNullOrWhiteSpace($env:POLYFEVER_RESULTS_DIR)) {
    $env:POLYFEVER_RESULTS_DIR = "results_v2"
}
$resultsDir = $env:POLYFEVER_RESULTS_DIR
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot $resultsDir) | Out-Null

$maxAttempts = 4
$t0 = Get-Date
$completed = $false

Write-Host "============================================================"
Write-Host "  FINISH ALL - Poly-FEVER benchmark + paper tables"
Write-Host "  Python  : $py"
Write-Host "  Out     : $resultsDir"
Write-Host "  Retries : up to $maxAttempts"
Write-Host "  Leave this window OPEN until it says DONE."
Write-Host "============================================================"

for ($attempt = 1; $attempt -le $maxAttempts; $attempt++) {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $log = Join-Path $PSScriptRoot ("{0}\finish_{1}.log" -f $resultsDir, $stamp)

    Write-Host ""
    Write-Host "--- attempt $attempt of $maxAttempts --------------------------------"
    Write-Host "    log: $log"
    Write-Host ""

    & $py -u main.py @args 2>&1 | Tee-Object -FilePath $log

    # Judge success by the sentinel main.py prints once every result is written,
    # not by the exit code: native deps here fault during DLL teardown and can
    # return a spurious non-zero code on a fully successful run.
    # Match on plain ASCII only: the sentinel contains an em dash, and how many
    # characters that decodes to depends on the console codepage, so a pattern
    # that spans it silently never matches.
    $completed = [bool](Select-String -Path $log -Pattern "all results written" -Quiet -SimpleMatch -ErrorAction SilentlyContinue)
    if ($completed) { break }

    Write-Host ""
    Write-Host "    stopped early - finished models stay cached, retrying..." -ForegroundColor Yellow
    if ($attempt -lt $maxAttempts) { Start-Sleep -Seconds 20 }
}

$mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)

Write-Host ""
Write-Host "============================================================"
if ($completed) {
    Write-Host "  TRAINING DONE in $mins min." -ForegroundColor Green
    Write-Host "  Generating paper tables and figures..."
    Write-Host ""
    & $py -u make_tables.py --results-dir $resultsDir
    Write-Host ""
    Write-Host "------------------------------------------------------------"
    Write-Host "  ALL DONE." -ForegroundColor Green
    Write-Host "  Results : $(Join-Path $PSScriptRoot $resultsDir)"
    Write-Host "  Tables  : ..\paper\report_build\generated\results_tables.tex"
    exit 0
} else {
    Write-Host "  STILL NOT FINISHED after $maxAttempts attempts ($mins min)." -ForegroundColor Red
    Write-Host "  Everything that trained is cached - just run this again."
    Write-Host "  If it keeps dying on Fusion: close GPU-heavy apps (BlueStacks,"
    Write-Host "  Discord, Edge) or drop FUSION_BATCH_SIZE to 8 in config.py."
    Write-Host "  Tables are still built from whatever finished:"
    Write-Host ""
    & $py -u make_tables.py --results-dir $resultsDir
    exit 1
}
