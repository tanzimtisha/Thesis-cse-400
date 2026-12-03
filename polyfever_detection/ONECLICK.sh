#!/usr/bin/env bash
# ===========================================================================
#  ONECLICK.sh - one command, everything that is left, in order.
#
#    conda activate oneclick
#    bash /mnt/d/tisha/Defence/polyfever_detection/ONECLICK.sh
#
#  What it does, sequentially:
#    1. Trains whatever the benchmark is still missing. Every finished model is
#       cached and resumes instantly; only models with no cached predictions train.
#    2. Rebuilds every metric, confusion matrix, chart and both ablations from
#       the cached predictions, so the whole folder is internally consistent.
#    3. Writes the paper-ready LaTeX tables + figures into
#       ../paper/report_build/generated/.
#    4. Prints the final numbers and a DONE banner.
#
#  It detaches itself, so CLOSING THIS TERMINAL WILL NOT KILL IT - that is
#  exactly how the 2026-07-28 run died at Fusion epoch 5. Ctrl-C also only
#  stops the log view, not the training.
#
#  Resumable and self-retrying: each model's test predictions are cached the
#  moment it finishes, so a crash costs only the model that was in flight.
#  Just run the same command again.
# ===========================================================================
set -u

SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
PROJ="$(dirname "$SELF")"
cd "$PROJ" || exit 1

RESULTS_DIR="${POLYFEVER_RESULTS_DIR:-results_v2}"
export POLYFEVER_RESULTS_DIR="$RESULTS_DIR"
mkdir -p "$RESULTS_DIR"

DONE_MARK="__ONECLICK_FINISHED__"
MAX_ATTEMPTS=4

# ===========================================================================
#  WORKER - the detached half that does the actual work.
# ===========================================================================
if [ "${1:-}" = "--worker" ]; then
    shift
    # Guarantees the launcher's log view always terminates, even on a crash or
    # a kill, instead of hanging on a tail that will never see the marker.
    trap 'echo; echo "$DONE_MARK"' EXIT

    # ---- pick the interpreter -------------------------------------------
    # Prefer whatever `conda activate` put on PATH, but only if it really has a
    # working CUDA torch; otherwise fall back so a forgotten activate still runs.
    PY=""
    for cand in "$(command -v python || true)" \
                "/home/noushad/miniconda3/envs/oneclick/bin/python" \
                "/mnt/c/Users/USERAS/AppData/Local/Programs/Python/Python310/python.exe"; do
        [ -z "$cand" ] && continue
        [ -x "$cand" ] || continue
        if "$cand" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
             >/dev/null 2>&1; then PY="$cand"; break; fi
    done
    if [ -z "$PY" ]; then
        echo "ERROR: found no Python with a working CUDA torch."
        echo "       Run 'conda activate oneclick' first, then rerun this script."
        exit 1
    fi

    # Reuse the Windows HF cache so the encoders are never re-downloaded.
    [ -d /mnt/e/huggingface ] && export HF_HOME=/mnt/e/huggingface
    export PYTHONUNBUFFERED=1
    export PYTHONIOENCODING=utf-8

    t0=$SECONDS
    echo "============================================================"
    echo "  ONECLICK - Poly-FEVER benchmark + paper tables"
    echo "  started : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "  python  : $PY"
    echo "  HF cache: ${HF_HOME:-<default>}"
    echo "  out dir : $PROJ/$RESULTS_DIR"
    echo "============================================================"

    # ---- STAGE 1: train whatever is missing ------------------------------
    trained=0
    for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
        echo
        echo ">>> STAGE 1/3  training  (attempt $attempt of $MAX_ATTEMPTS)"
        echo
        "$PY" -u main.py "$@"
        # Judge success by the sentinel main.py prints once every result is
        # written, not by the exit code: native deps here fault during teardown
        # and can return a spurious non-zero code on a fully successful run.
        # Done means EVERY model the config defines has cached predictions. The
        # list is read from config.py rather than hardcoded, so adding a baseline
        # can never be silently reported as finished while it is still missing.
        if "$PY" - "$PROJ/$RESULTS_DIR" <<'PYEOF'
import os, sys
from config import TRANSFORMER_MODELS, FUSION_DISPLAY_NAME, FUSION_ABLATION_DISPLAY_NAME
names = ["Logistic Regression", "SVM", "BiLSTM", *TRANSFORMER_MODELS,
         FUSION_DISPLAY_NAME, FUSION_ABLATION_DISPLAY_NAME]
d = os.path.join(sys.argv[1], "preds")
have = set(os.listdir(d)) if os.path.isdir(d) else set()
missing = [n for n in names if n.replace(" ", "_").replace("/", "_") + ".npz" not in have]
if missing:
    print("    still missing: " + ", ".join(missing))
sys.exit(1 if missing else 0)
PYEOF
        then trained=1; break; fi
        echo
        echo "    stopped early - finished models stay cached, retrying..."
        [ "$attempt" -lt "$MAX_ATTEMPTS" ] && sleep 20
    done

    if [ "$trained" -ne 1 ]; then
        echo
        echo "WARNING: not every model finished after $MAX_ATTEMPTS attempts."
        echo "         Everything that trained IS cached - rerun this same command."
        echo "         If it keeps dying on Fusion: close GPU-heavy apps"
        echo "         (BlueStacks, Discord, Edge) or set FUSION_BATCH_SIZE=8"
        echo "         in config.py. Continuing with whatever finished."
    fi

    # ---- STAGE 2: rebuild every artefact from the prediction cache --------
    # Always run, even on a partial stage 1: this is what guarantees the CSVs,
    # charts and both ablations all describe the same set of models.
    echo
    echo ">>> STAGE 2/3  rebuilding charts + ablations from cached predictions"
    echo
    # Forward a --max-claims sanity cap so the rebuild uses the SAME split the
    # cached predictions were trained under; without it the fingerprints differ
    # and nothing can be rebuilt.
    cap=""
    prev=""
    for a in "$@"; do
        [ "$prev" = "--max-claims" ] && cap="$a"
        case "$a" in --max-claims=*) cap="${a#*=}" ;; esac
        prev="$a"
    done
    if [ -n "$cap" ]; then
        "$PY" -u rebuild_from_cache.py --results-dir "$RESULTS_DIR" --max-claims "$cap"
    else
        "$PY" -u rebuild_from_cache.py --results-dir "$RESULTS_DIR"
    fi

    # ---- STAGE 3: paper tables -------------------------------------------
    echo
    echo ">>> STAGE 3/3  writing the paper tables and figures"
    echo
    if [ -n "$cap" ]; then
        # A capped run is a sanity check on a few thousand claims. Publishing its
        # numbers would silently replace the real tables in the report folder with
        # meaningless ones, so the paper is left untouched.
        echo "    SKIPPED - this is a --max-claims sanity run ($cap claims)."
        echo "    The paper tables were left untouched. Rerun without --max-claims"
        echo "    to publish, or: python make_tables.py --results-dir $RESULTS_DIR"
    else
        "$PY" -u make_tables.py --results-dir "$RESULTS_DIR"
    fi

    # ---- final numbers, so the whole result is readable in this one log ---
    echo
    echo "============================================================"
    echo "  FINAL NUMBERS"
    echo "============================================================"
    for f in model_comparison.csv ablation_language.csv ablation_length.csv; do
        echo
        echo "--- $f ---"
        cat "$RESULTS_DIR/$f" 2>/dev/null || echo "(missing)"
    done

    mins=$(( (SECONDS - t0) / 60 ))
    echo
    echo "============================================================"
    echo "  DONE in ${mins} min  ($(date '+%Y-%m-%d %H:%M:%S'))"
    echo "  results : $PROJ/$RESULTS_DIR"
    echo "  tables  : $PROJ/../paper/report_build/generated/results_tables.tex"
    echo "============================================================"
    exit 0
fi

# ===========================================================================
#  LAUNCHER - detaches the worker, then just shows its log.
# ===========================================================================
LOG="$PROJ/$RESULTS_DIR/oneclick_$(date +%Y%m%d_%H%M%S).log"
: > "$LOG"

setsid nohup bash "$SELF" --worker "$@" >>"$LOG" 2>&1 </dev/null &

echo "============================================================"
echo "  ONECLICK started, detached (pid $!)."
echo "  Closing this terminal will NOT stop it."
echo "  Ctrl-C only closes this log view."
echo
echo "  log : $LOG"
echo "  stop: pkill -f 'main.py'"
echo "============================================================"
echo

# Follow the log until the worker signals it is finished.
tail -n +1 -f "$LOG" | sed "/$DONE_MARK/q"

echo
echo "  (log view ended - full log: $LOG)"
