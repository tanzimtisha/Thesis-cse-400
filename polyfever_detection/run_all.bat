@echo off
REM ==========================================================================
REM  Poly-FEVER full benchmark  --  single set-and-forget command.
REM
REM  Just double-click this file (or run  run_all.bat  in a terminal). It trains
REM  and evaluates all six detectors (LR, SVM, BiLSTM, RoBERTa, DeBERTa,
REM  BanglaBERT) on the full dataset, does the language + length ablations, and
REM  writes everything to the  results\  folder plus a timestamped log.
REM
REM  Safe to leave running for hours. If it stops for any reason, run it again
REM  and it resumes from the last finished model (nothing is redone).
REM
REM  Optional pass-through args, e.g. a quick subset run:
REM      run_all.bat --max-claims 8000
REM ==========================================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" %*
echo.
pause
