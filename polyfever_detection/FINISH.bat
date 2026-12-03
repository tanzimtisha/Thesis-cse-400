@echo off
REM ==========================================================================
REM  Double-click this, or run it from a terminal. One command, everything
REM  that is left: trains the missing models (Fusion + Fusion-NoGate), rebuilds
REM  every plot and both ablations, and writes the paper-ready LaTeX tables.
REM
REM  Safe to re-run at any time - finished models are cached and skipped.
REM  Expect roughly 6-8 hours: the six baselines are already cached, but Fusion
REM  and Fusion-NoGate are two dual-encoder models at ~20 min per epoch. Leave
REM  it overnight. Stopping after Fusion still keeps that result - it is cached
REM  the moment it finishes, and only the optional ablation is lost.
REM
REM  Optional pass-through args, e.g. a 10-minute sanity check:
REM      FINISH.bat --max-claims 4000
REM ==========================================================================
cd /d "%~dp0"
set POLYFEVER_RESULTS_DIR=results_v2
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0finish_all.ps1" %*
echo.
pause
