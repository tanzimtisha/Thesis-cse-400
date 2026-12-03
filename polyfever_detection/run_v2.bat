@echo off
REM ==========================================================================
REM  Poly-FEVER benchmark  --  V2 RUN (retrained, fair epoch budget).
REM
REM  Double-click this file. It retrains every neural model with a proper
REM  12-epoch budget ended by early stopping (v1 capped them at 5-6 and none of
REM  them ever early-stopped, so every neural result was under-trained), and it
REM  trains BOTH fusion variants:
REM
REM      Fusion          our proposed model, gate is load-bearing
REM      Fusion-NoGate   same model with the gate bypassed (the ablation)
REM
REM  Everything is written to  results_v2\  -- the existing  results\  folder is
REM  NOT touched, so the current paper-ready numbers survive if this run fails
REM  or turns out worse.
REM
REM  Expect roughly 9-11 hours. Safe to leave overnight: if it stops for any
REM  reason, run it again and it resumes from the last finished model.
REM
REM  Optional pass-through args, e.g. a quick sanity run:
REM      run_v2.bat --max-claims 4000
REM ==========================================================================
set POLYFEVER_RESULTS_DIR=results_v2
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" %*
echo.
pause
