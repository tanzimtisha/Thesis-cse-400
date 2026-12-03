"""Rebuild every downstream artefact from the cached test predictions.

Training is the only expensive step; cache.py stores each model's predictions on
the full, ordered test set, so metrics, confusion matrices, the comparison
bar/radar and both ablations can all be regenerated without a GPU or a single
epoch of training. Use this when the plots or ablation CSVs in a results folder
are stale, missing, or were overwritten by a smaller --max-claims run, but the
prediction cache is intact.

    python rebuild_from_cache.py                       # rebuild ./results
    python rebuild_from_cache.py --results-dir results_v2

Predictions whose fingerprint does not match the current split are reported and
skipped rather than silently misaligned.
"""
import argparse
import os
import sys

# Pick the results folder BEFORE config is imported: RESULTS_DIR/PREDS_DIR are
# resolved from the environment at import time.
_ap = argparse.ArgumentParser(description="rebuild plots/tables from cached predictions")
_ap.add_argument("--results-dir", default=None, help="results folder (default: results)")
_ap.add_argument("--max-claims", type=int, default=None,
                 help="rebuild against a capped split instead of the full one; must "
                      "match the cap the cached predictions were trained under")
_args = _ap.parse_args()
if _args.results_dir:
    os.environ["POLYFEVER_RESULTS_DIR"] = _args.results_dir
# Default to the FULL split: a stale POLYFEVER_MAX_CLAIMS left in the environment
# would otherwise silently rebuild the paper off a small subset.
os.environ.pop("POLYFEVER_MAX_CLAIMS", None)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

import cache
import router
from config import RESULTS_DIR, PREDS_DIR
from data_loader import load_splits, xy
from evaluation import (compute_metrics, plot_confusion_matrix,
                        plot_comparison_bar, plot_radar_chart,
                        ablation_language, ablation_length)
from sklearn.metrics import classification_report

# Report order: classical, recurrent, transformer, ours. Anything unlisted is
# appended alphabetically so a new model still shows up.
ORDER = ["Logistic Regression", "SVM", "BiLSTM", "RoBERTa", "DeBERTa",
         "BanglaBERT", "XLM-R", "Fusion", "Fusion-NoGate"]


def cached_models():
    """{display name: npz path} for every prediction file in the cache folder."""
    if not os.path.isdir(PREDS_DIR):
        return {}
    found = {}
    for fn in sorted(os.listdir(PREDS_DIR)):
        if fn.endswith(".npz"):
            found[fn[:-4].replace("_", " ")] = os.path.join(PREDS_DIR, fn)
    # cache._path() maps spaces to underscores, so "Fusion-NoGate" round-trips
    # but a genuine underscore in a name would not; ORDER is the source of truth.
    fixed = {}
    for name in found:
        match = next((o for o in ORDER if o.replace(" ", "_") == name.replace(" ", "_")), name)
        fixed[match] = found[name]
    return fixed


def main():
    print("=" * 62)
    print("  REBUILD FROM CACHE  (no training, no GPU)")
    print("  results dir : " + os.path.abspath(RESULTS_DIR))
    print("=" * 62)

    scope = "full" if _args.max_claims is None else "{:,}-claim".format(_args.max_claims)
    print("\n[1/4] Loading the dataset and rebuilding the {} split...".format(scope), flush=True)
    train_df, test_df = load_splits(max_claims=_args.max_claims)
    _, y_test = xy(test_df)
    fp = cache.fingerprint(test_df)
    print("  test rows   : {:,}".format(len(test_df)))
    print("  fingerprint : " + fp)

    found = cached_models()
    if not found:
        print("\nERROR: no cached predictions in " + PREDS_DIR)
        return 1

    print("\n[2/4] Loading cached predictions...", flush=True)
    names = [n for n in ORDER if n in found] + sorted(n for n in found if n not in ORDER)
    preds_by_model, skipped = {}, []
    for name in names:
        if cache.has(name, fp):
            preds_by_model[name] = cache.load(name, fp)
            print("  [ok]   {:<16} {:,} predictions".format(name, len(preds_by_model[name])))
        else:
            skipped.append(name)
            print("  [SKIP] {:<16} fingerprint mismatch (trained on a different split)".format(name))

    if not preds_by_model:
        print("\nERROR: every cached prediction belongs to a different split.")
        print("       Nothing can be rebuilt without retraining.")
        return 1

    # The router is derived, not trained: it only needs its two components cached.
    routed = router.route(preds_by_model, test_df["text"].tolist())
    if routed is not None:
        preds_by_model[router.ROUTER_NAME] = routed
        print("  [derived] {:<14} {} on Bangla script, {} otherwise (no training)".format(
            router.ROUTER_NAME, router.ROUTER_BANGLA, router.ROUTER_OTHER))
    else:
        print("  [--]   {:<16} needs {} and {} cached - not built".format(
            router.ROUTER_NAME, router.ROUTER_BANGLA, router.ROUTER_OTHER))

    print("\n[3/4] Metrics + confusion matrices...", flush=True)
    rows = []
    for name, preds in preds_by_model.items():
        rows.append(compute_metrics(y_test, preds, model_name=name))
        plot_confusion_matrix(y_test, preds, name)
        print(classification_report(y_test, preds,
              target_names=["Hallucinated", "Correct"], digits=4, zero_division=0))

    results_df = pd.DataFrame(rows).set_index("Model").round(4)
    results_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))
    print(results_df.to_string())
    plot_comparison_bar(results_df)
    plot_radar_chart(results_df)

    print("\n[4/4] Ablations...", flush=True)
    ablation_language(preds_by_model, test_df)
    ablation_length(preds_by_model, test_df)

    print("\n" + "=" * 62)
    print("  REBUILT {} models: {}".format(len(preds_by_model), ", ".join(preds_by_model)))
    if skipped:
        print("  SKIPPED (stale cache): " + ", ".join(skipped))
    print("  Written to: " + os.path.abspath(RESULTS_DIR))
    print("=" * 62)
    print("[done] pipeline complete - all results written.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
