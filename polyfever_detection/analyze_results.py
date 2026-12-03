"""Post-hoc analysis of the finished benchmark - significance and routing.

The top models land within a few thousandths of macro-F1 of each other on 38,793
test rows, far too close to rank by eye. This answers what the paper must answer:

  1. Does the proposed Fusion detector beat EACH of its two components
     (BanglaBERT and XLM-R), or is any gap noise?
  2. Does the learned gate earn its place? (Fusion vs the Fusion-NoGate ablation.)
  3. Does the learned fusion beat the trivial ROUTER built from the very same two
     encoders and the same script signal? (router.py - pairing fixed by config.)

Also reports a search over every model pairing as an ORACLE UPPER BOUND only: that
pairing is chosen by looking at test scores, so it is not a legitimate result.

Reads only the cached predictions - no GPU, no retraining.

    python analyze_results.py --results-dir results_v2
"""
import argparse
import os
import sys

import numpy as np

_ap = argparse.ArgumentParser()
_ap.add_argument("--results-dir", default="results_v2")
_ap.add_argument("--max-claims", type=int, default=None,
                 help="only for smoke tests on a capped split")
_ap.add_argument("--bootstrap", type=int, default=2000)
_args = _ap.parse_args()
os.environ["POLYFEVER_RESULTS_DIR"] = _args.results_dir
os.environ.pop("POLYFEVER_MAX_CLAIMS", None)

import cache
import router
from config import PREDS_DIR
from data_loader import load_splits, xy
from sklearn.metrics import f1_score

RNG = np.random.default_rng(42)
LINE = "=" * 78


def macro_f1(y, p):
    return f1_score(y, p, average="macro", zero_division=0)


def mcnemar(y, a, b):
    """McNemar on the models' disagreements: under H0 each is a fair coin flip."""
    from scipy import stats
    a_ok, b_ok = (a == y), (b == y)
    a_wins = int(np.sum(a_ok & ~b_ok))
    b_wins = int(np.sum(~a_ok & b_ok))
    n = a_wins + b_wins
    p = stats.binomtest(a_wins, n, 0.5).pvalue if n else 1.0
    return a_wins, b_wins, p


def boot_ci(y, a, b, n_boot):
    """95% percentile CI for macroF1(a) - macroF1(b), resampling test rows."""
    n = len(y)
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, n, n)
        d[i] = macro_f1(y[idx], a[idx]) - macro_f1(y[idx], b[idx])
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def head_to_head(y, na, a, nb, b, n_boot):
    a_wins, b_wins, p = mcnemar(y, a, b)
    diff = macro_f1(y, a) - macro_f1(y, b)
    lo, hi = boot_ci(y, a, b, n_boot)
    # The two tests answer different questions and can disagree, so both are
    # reported rather than collapsed into one label that hides the disagreement.
    ci_says = "excludes 0" if lo * hi > 0 else "includes 0"
    print("\n  {}  vs  {}".format(na, nb))
    print("    macro-F1 diff  : {:+.4f}   95% CI [{:+.4f}, {:+.4f}]  ({})".format(diff, lo, hi, ci_says))
    print("    disagreements  : {} favour {}, {} favour {}".format(a_wins, na, b_wins, nb))
    print("    McNemar p      : {:.2e}  ({})".format(p, "p<0.05" if p < 0.05 else "p>=0.05"))


def main():
    _, test_df = load_splits(max_claims=_args.max_claims)
    _, y = xy(test_df)
    y = np.asarray(y).astype(int)
    texts = test_df["text"].tolist()
    is_bn = test_df["language"].to_numpy() == "bn"        # ground truth, for the table
    script_bn = router.script_is_bangla(texts)              # what the router sees

    fp = cache.fingerprint(test_df)
    preds = {}
    for fn in sorted(os.listdir(PREDS_DIR)):
        if fn.endswith(".npz"):
            name = fn[:-4].replace("_", " ")
            if cache.has(name, fp):
                preds[name] = cache.load(name, fp)
    if not preds:
        print("no usable cached predictions")
        return 1

    print(LINE)
    print("  PER-LANGUAGE MACRO-F1   (n={:,}: bn={:,}, en={:,})".format(
        len(y), int(is_bn.sum()), int((~is_bn).sum())))
    print("  script detection agrees with the dataset language on {:.3%} of rows".format(
        float(np.mean(script_bn == is_bn))))
    print(LINE)
    print("{:<22}{:>9}{:>9}{:>9}{:>12}".format("Model", "All", "BN", "EN", "EN-BN gap"))
    ranked = []
    for name, p in preds.items():
        a = macro_f1(y, p)
        bn, en = macro_f1(y[is_bn], p[is_bn]), macro_f1(y[~is_bn], p[~is_bn])
        ranked.append((a, name))
        print("{:<22}{:>9.4f}{:>9.4f}{:>9.4f}{:>+12.4f}".format(name, a, bn, en, en - bn))
    ranked.sort(reverse=True)
    best_single = ranked[0][1]

    # ---- pre-specified router: the legitimate result ------------------------
    routed = router.route(preds, texts)
    print("\n" + LINE)
    print("  PRE-SPECIFIED ROUTER  {} on Bangla script, {} otherwise".format(
        router.ROUTER_BANGLA, router.ROUTER_OTHER))
    print("  pairing fixed by the fusion architecture - NOT chosen on test scores")
    print(LINE)
    if routed is None:
        print("  not available: needs both {} and {} cached.".format(
            router.ROUTER_BANGLA, router.ROUTER_OTHER))
    else:
        print("  macro-F1 = {:.4f}".format(macro_f1(y, routed)))

    # ---- oracle search: upper bound only -----------------------------------
    print("\n" + LINE)
    print("  ORACLE ROUTER SEARCH - every pairing, picked BY TEST SCORE")
    print("  upper bound only. Selecting on test leaks; do NOT report as a result.")
    print(LINE)
    combos = sorted(((macro_f1(y, np.where(script_bn, preds[b], preds[e])), b, e)
                     for b in preds for e in preds), reverse=True)
    print("{:<22}{:<22}{:>9}".format("BN model", "EN model", "MacroF1"))
    for f, b, e in combos[:5]:
        print("{:<22}{:<22}{:>9.4f}".format(b, e, f))

    # ---- head-to-head significance -----------------------------------------
    print("\n" + LINE)
    print("  HEAD-TO-HEAD  (McNemar on paired errors + bootstrap CI on macro-F1)")
    print(LINE)
    pairs = []
    if "Fusion" in preds:
        for other in (router.ROUTER_BANGLA, router.ROUTER_OTHER, "Fusion-NoGate"):
            if other in preds:
                pairs.append(("Fusion", preds["Fusion"], other, preds[other]))
    if routed is not None:
        if "Fusion" in preds:
            pairs.append(("Router", routed, "Fusion", preds["Fusion"]))
        pairs.append(("Router", routed, best_single, preds[best_single]))
    for na, a, nb, b in pairs:
        head_to_head(y, na, a, nb, b, _args.bootstrap)

    print("\n" + LINE)
    print("  best single model : {} ({:.4f})".format(best_single, ranked[0][0]))
    if routed is not None:
        print("  pre-specified router: {:.4f}".format(macro_f1(y, routed)))
    print("  oracle upper bound  : {} / {} ({:.4f})".format(combos[0][1], combos[0][2], combos[0][0]))
    print(LINE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
