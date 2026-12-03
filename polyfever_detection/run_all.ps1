# Poly-FEVER full benchmark — set-and-forget runner.
#
# Runs the complete train -> val -> test -> ablations pipeline for all six
# detectors on the full ~155k-example dataset, tees every line to a timestamped
# log, and is safely re-runnable: if it stops for any reason (crash, closed
# window, machine sleep), just launch it again and it resumes from the last
# finished model via the predictions cache in results\preds\.
#
# Usage (normally via run_all.bat):
#   powershell -File run_all.ps1                 # full run, all models
#   powershell -File run_all.ps1 --max-claims 8000   # pass-through args to main.py

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

# Project's Python 3.10 (torch 2.11+cu128); fall back to PATH if it moves.
$py = "C:\Users\USERAS\AppData\Local\Programs\Python\Python310\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"

# Honour POLYFEVER_RESULTS_DIR so an alternate run (e.g. run_v2.bat) keeps its
# log next to its own results instead of writing into the previous run's folder.
$resultsDir = $env:POLYFEVER_RESULTS_DIR
if ([string]::IsNullOrWhiteSpace($resultsDir)) { $resultsDir = "results" }

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = Join-Path $PSScriptRoot ("{0}\run_{1}.log" -f $resultsDir, $stamp)
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null

Write-Host "============================================================"
Write-Host "  Poly-FEVER full benchmark (8 models, full ~155k data)"
Write-Host "  Out : $resultsDir"
Write-Host "  Log : $log"
Write-Host "  Note: resumable — if this stops, just run it again."
Write-Host "============================================================"

$t0 = Get-Date
& $py -u main.py @args 2>&1 | Tee-Object -FilePath $log
$code = $LASTEXITCODE
$mins = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)

# Judge success by the completion sentinel main.py prints once every result is
# written, NOT by the exit code: on Windows some native deps fault during DLL
# teardown and return a spurious non-zero code even on a fully successful run.
$completed = [bool](Select-String -Path $log -Pattern "all results written" -Quiet -SimpleMatch -ErrorAction SilentlyContinue)

Write-Host ""
Write-Host "------------------------------------------------------------"
if ($completed) {
    Write-Host "  DONE in $mins min - pipeline completed, all results written."
} else {
    Write-Host "  STOPPED after $mins min (exit code $code)."
    Write-Host "  Re-run this to resume from the last finished model."
}
Write-Host "  Results : $(Join-Path $PSScriptRoot $resultsDir)"
Write-Host "  Full log: $log"
Write-Host "------------------------------------------------------------"
if ($completed) { exit 0 } else { exit 1 }
