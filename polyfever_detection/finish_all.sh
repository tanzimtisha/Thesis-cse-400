#!/usr/bin/env bash
# ===========================================================================
#  FINISH ALL (WSL / Linux shell edition) - one shot at every remaining step.
#  Windows equivalent: FINISH.bat
#
#  1. Trains whatever is still missing from the v2 benchmark (the six baselines
#     are already cached, so in practice: Fusion, then Fusion-NoGate).
#  2. Rebuilds the comparison table, bar chart, radar chart and both ablations
#     from the cached predictions.
#  3. Regenerates the paper-ready LaTeX tables and copies every figure into
#     paper/report_build/generated/.
#
#  Runs the project's WINDOWS python.exe from inside WSL: that is what has the
#  CUDA build of torch and the E:\huggingface model cache. Verified working.
#
#  Resumable AND self-retrying: each model's test predictions are cached the
#  moment it finishes, so a crash costs only the model that was in flight.
#
#  Usage:
#     bash finish_all.sh              # run here, watch it
#     bash finish_all.sh --bg         # detach, survives closing the terminal
#     bash finish_all.sh --max-claims 4000    # quick sanity run
# ===========================================================================
set -u

SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SELF")" || exit 1

export POLYFEVER_RESULTS_DIR="${POLYFEVER_RESULTS_DIR:-results_v2}"
mkdir -p "$POLYFEVER_RESULTS_DIR"

# ---- detach mode: re-launch ourselves immune to the terminal closing -------
if [ "${1:-}" = "--bg" ]; then
    shift
    OUT="$(pwd)/$POLYFEVER_RESULTS_DIR/finish_bg_$(date +%Y%m%d_%H%M%S).out"
    setsid nohup bash "$SELF" "$@" > "$OUT" 2>&1 < /dev/null &
    echo "Started in the background (pid $!)."
    echo "It now survives closing this terminal."
    echo
    echo "  follow : tail -f \"$OUT\""
    echo "  stop   : pkill -f 'main.py'"
    exit 0
fi

# ---- find the project's Windows Python ------------------------------------
PY=""
for c in "/mnt/c/Users/USERAS/AppData/Local/Programs/Python/Python310/python.exe" \
         "/mnt/c/Users/USERAS/AppData/Local/Programs/Python/Python311/python.exe"; do
    if [ -f "$c" ]; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
    echo "WARNING: the Windows Python was not found under /mnt/c."
    echo "         Is the C: drive mounted? (ls /mnt/c)"
    echo "         Falling back to the Linux python3 - it likely has no CUDA torch."
    PY="$(command -v python3 || true)"
fi
[ -z "$PY" ] && { echo "ERROR: no usable Python found."; exit 1; }

export PYTHONUNBUFFERED=1
export PYTHONIOENCODING=utf-8

MAX_ATTEMPTS=4
t0=$SECONDS
ok=0

echo "============================================================"
echo "  FINISH ALL - Poly-FEVER benchmark + paper tables"
echo "  Python  : $PY"
echo "  Out     : $POLYFEVER_RESULTS_DIR"
echo "  Retries : up to $MAX_ATTEMPTS"
echo "============================================================"

for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
    log="$POLYFEVER_RESULTS_DIR/finish_$(date +%Y%m%d_%H%M%S).log"
    echo
    echo "--- attempt $attempt of $MAX_ATTEMPTS ------------------------------"
    echo "    log: $log"
    echo

    "$PY" -u main.py "$@" 2>&1 | tee "$log"

    # Judge success by the sentinel main.py prints once every result is written,
    # not by the exit code: native deps here fault during DLL teardown and can
    # return a spurious non-zero code on a fully successful run. Match plain
    # ASCII only - the sentence itself contains an em dash whose decoding
    # depends on the console codepage.
    if grep -q "all results written" "$log"; then ok=1; break; fi

    echo
    echo "    stopped early - finished models stay cached, retrying..."
    [ "$attempt" -lt "$MAX_ATTEMPTS" ] && sleep 20
done

mins=$(( (SECONDS - t0) / 60 ))

echo
echo "============================================================"
if [ "$ok" -eq 1 ]; then
    echo "  TRAINING DONE in ${mins} min."
    echo "  Generating paper tables and figures..."
    echo
    "$PY" -u make_tables.py --results-dir "$POLYFEVER_RESULTS_DIR"
    echo
    echo "------------------------------------------------------------"
    echo "  ALL DONE."
    echo "  Results : $(pwd)/$POLYFEVER_RESULTS_DIR"
    echo "  Tables  : ../paper/report_build/generated/results_tables.tex"
    exit 0
else
    echo "  STILL NOT FINISHED after $MAX_ATTEMPTS attempts (${mins} min)."
    echo "  Everything that trained is cached - just run this again."
    echo "  If it keeps dying on Fusion: close GPU-heavy apps (BlueStacks,"
    echo "  Discord, Edge) or drop FUSION_BATCH_SIZE to 8 in config.py."
    echo "  Tables are still built from whatever finished:"
    echo
    "$PY" -u make_tables.py --results-dir "$POLYFEVER_RESULTS_DIR"
    exit 1
fi
