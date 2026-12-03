"""Thesis figures that the pipeline's own plots do not cover.

The pipeline charts show accuracy/precision/recall/F1 of the hallucinated class,
but the thesis ranks models on macro-F1 and its headline finding is the gap
between English and Bangla. This script draws exactly those two views from the
cached test predictions:

  fig_macro_f1_ci.pdf     macro-F1 per model with a 95% bootstrap interval
  fig_language_gap.pdf    English vs Bangla macro-F1 per model (dumbbell)

Colors are validated for colour-vision deficiency on a white page (dataviz
validator): green/violet for baselines vs ours, blue/orange for English vs Bangla.

    python make_figures.py --results-dir results_v2
"""
import argparse
import os
import shutil
import sys

import numpy as np

_ap = argparse.ArgumentParser()
_ap.add_argument("--results-dir", default="results_v2")
_ap.add_argument("--bootstrap", type=int, default=2000)
_args = _ap.parse_args()
os.environ["POLYFEVER_RESULTS_DIR"] = _args.results_dir
os.environ.pop("POLYFEVER_MAX_CLAIMS", None)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cache
import router
from config import PREDS_DIR, RESULTS_DIR
from data_loader import load_splits, xy

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT_DIR = os.path.abspath(os.path.join(HERE, "..", "paper", "report_build", "generated"))

# ---- chart tokens (light, print) --------------------------------------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
C_BASE, C_OURS = "#008300", "#4a3aa7"     # validated pair
C_EN, C_BN = "#2a78d6", "#eb6834"         # validated pair

OURS = {"Fusion", "Fusion-NoGate", "Router"}
PRETRAIN = {
    "Logistic Regression": "no pretraining", "SVM": "no pretraining",
    "BiLSTM": "no pretraining", "RoBERTa": "English", "DeBERTa": "English",
    "XLM-R": "multilingual", "BanglaBERT": "Bangla",
    "Fusion": "Bangla + multilingual", "Fusion-NoGate": "Bangla + multilingual",
    "Router": "Bangla + multilingual",
}


def macro_f1(y, p):
    """Binary macro-F1 from counts; vectorised over a leading bootstrap axis."""
    tp1 = np.sum((y == 1) & (p == 1), axis=-1)
    tp0 = np.sum((y == 0) & (p == 0), axis=-1)
    fp1 = np.sum((y == 0) & (p == 1), axis=-1)   # = fn0
    fn1 = np.sum((y == 1) & (p == 0), axis=-1)   # = fp0
    f1_1 = 2 * tp1 / np.maximum(2 * tp1 + fp1 + fn1, 1)
    f1_0 = 2 * tp0 / np.maximum(2 * tp0 + fn1 + fp1, 1)
    return (f1_0 + f1_1) / 2


def boot_ci(y, preds, n_boot, chunk=100, seed=42):
    """Percentile 95% interval per model. The same resampled rows are used for
    every model so the intervals are computed on identical bootstrap samples."""
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = {k: [] for k in preds}
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(b, n))
        yb = y[idx]
        for k, p in preds.items():
            draws[k].append(macro_f1(yb, p[idx]))
        done += b
    return {k: (float(np.percentile(np.concatenate(v), 2.5)),
                float(np.percentile(np.concatenate(v), 97.5))) for k, v in draws.items()}


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="x", colors=INK2, labelsize=8.5, length=0)
    ax.tick_params(axis="y", colors=INK, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)


def save(fig, name):
    for ext in ("pdf", "png"):
        path = os.path.join(RESULTS_DIR, name + "." + ext)
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=SURFACE)
    os.makedirs(REPORT_DIR, exist_ok=True)
    shutil.copy2(os.path.join(RESULTS_DIR, name + ".pdf"), os.path.join(REPORT_DIR, name + ".pdf"))
    print("  saved " + name + " (.pdf, .png) and copied the pdf to the report folder")


def fig_macro_f1(y, preds, ci):
    scores = {k: float(macro_f1(y, p)) for k, p in preds.items()}
    order = sorted(scores, key=scores.get)                  # best ends up on top
    best_single = max((k for k in scores if k not in OURS), key=scores.get)

    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    style(ax)
    for i, k in enumerate(order):
        c = C_OURS if k in OURS else C_BASE
        lo, hi = ci[k]
        ax.plot([lo, hi], [i, i], color=c, linewidth=1.6, solid_capstyle="round", zorder=2)
        ax.plot(scores[k], i, "o", markersize=7, color=c, markeredgecolor=SURFACE,
                markeredgewidth=1.5, zorder=3)
        if k in OURS or k == best_single:                   # label selectively
            ax.text(hi + 0.0015, i, "{:.3f}".format(scores[k]), va="center",
                    fontsize=8, color=INK2)
    ax.axvline(scores[best_single], color=MUTED, linewidth=0.8, zorder=1)
    ax.text(scores[best_single], len(order) - 0.35, "best single model", ha="center",
            va="bottom", fontsize=7.5, color=MUTED)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.set_xlabel("Macro-F1 on the test set (95% bootstrap interval)", color=INK2, fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", linestyle="-", color=C_BASE, markersize=6, label="Baseline"),
               plt.Line2D([], [], marker="o", linestyle="-", color=C_OURS, markersize=6, label="Ours")]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)
    save(fig, "fig_macro_f1_ci")
    plt.close(fig)


def fig_language_gap(y, preds, is_bn):
    rows = []
    for k, p in preds.items():
        en, bn = float(macro_f1(y[~is_bn], p[~is_bn])), float(macro_f1(y[is_bn], p[is_bn]))
        rows.append((en - bn, k, en, bn))
    rows.sort()                                             # largest English lead on top

    fig, ax = plt.subplots(figsize=(6.3, 4.3))
    style(ax)
    for i, (gap, k, en, bn) in enumerate(rows):
        ax.plot([min(en, bn), max(en, bn)], [i, i], color=AXIS, linewidth=2, zorder=1,
                solid_capstyle="round")
        ax.plot(en, i, "o", markersize=7.5, color=C_EN, markeredgecolor=SURFACE,
                markeredgewidth=1.5, zorder=3)
        ax.plot(bn, i, "o", markersize=7.5, color=C_BN, markeredgecolor=SURFACE,
                markeredgewidth=1.5, zorder=3)
    labels = ["{}  ({})".format(k, PRETRAIN.get(k, "?")) for _, k, _, _ in rows]
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    lo = min(min(r[2], r[3]) for r in rows)
    hi = max(max(r[2], r[3]) for r in rows)
    ax.set_xlim(lo - 0.01, hi + 0.035)
    # The gap is the finding, so it gets its own right-hand column in secondary ink.
    xg = hi + 0.03
    for i, (gap, k, _, _) in enumerate(rows):
        ax.text(xg, i, "{:+.3f}".format(gap).replace("-", "−"), ha="right", va="center",
                fontsize=8, color=INK2)
    ax.text(xg, len(rows) - 0.45, "EN − BN", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_xlabel("Macro-F1 on the test set", color=INK2, fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=C_EN, markersize=6.5, label="English claims"),
               plt.Line2D([], [], marker="o", linestyle="", color=C_BN, markersize=6.5, label="Bangla claims")]
    # Above the plot: every row below is data, so there is no empty corner to use.
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2,
              frameon=False, fontsize=8.5, labelcolor=INK, borderaxespad=0.0)
    save(fig, "fig_language_gap")
    plt.close(fig)


def main():
    _, test_df = load_splits(max_claims=None, verbose=False)
    _, y = xy(test_df)
    y = np.asarray(y).astype(int)
    is_bn = test_df["language"].to_numpy() == "bn"
    fp = cache.fingerprint(test_df)
    preds = {}
    for fn in sorted(os.listdir(PREDS_DIR)):
        if fn.endswith(".npz"):
            name = fn[:-4].replace("_", " ")
            if cache.has(name, fp):
                preds[name] = cache.load(name, fp).astype(int)
    routed = router.route(preds, test_df["text"].tolist())
    if routed is not None:
        preds[router.ROUTER_NAME] = routed.astype(int)
    print("models: " + ", ".join(preds))

    print("bootstrapping {} resamples...".format(_args.bootstrap), flush=True)
    ci = boot_ci(y, preds, _args.bootstrap)
    for k in sorted(ci, key=lambda k: -macro_f1(y, preds[k])):
        print("  {:<20} {:.4f}  [{:.4f}, {:.4f}]".format(k, macro_f1(y, preds[k]), *ci[k]))
    fig_macro_f1(y, preds, ci)
    fig_language_gap(y, preds, is_bn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
