"""Bangla-English hallucination-detection benchmark on Poly-FEVER — full pipeline.

Detectors compared on identical single-claim input:
  classical  : Logistic Regression, SVM          (TF-IDF)
  recurrent  : BiLSTM
  transformer: RoBERTa, DeBERTa, BanglaBERT       (fine-tuned)
  ours       : Fusion (BanglaBERT + XLM-R, language-gated), plus the
               Fusion-NoGate ablation that bypasses the gate

Protocol: id-level leakage-free split, English-vs-Bangla cross-lingual ablation,
fully offline & reproducible (seed=42).

Examples:
  python main.py --skip-transformers                 # classical + BiLSTM
  python main.py --max-claims 6000                   # fast full run on a subset
  python main.py --models RoBERTa                     # one transformer only
"""
import sys
import os
import argparse
import time

# ── UTF-8 stdout on Windows (Bangla in logs) ─────────────────────────────────
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ── torch DLL path fix, before any torch import (Windows) ─────────────────────
if sys.platform == "win32":
    import site as _site
    for _sp in _site.getsitepackages():
        _tlib = os.path.join(_sp, "torch", "lib")
        if os.path.isdir(_tlib):
            os.environ["PATH"] = _tlib + os.pathsep + os.environ.get("PATH", "")
            os.add_dll_directory(_tlib)
            break
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as _plt_preload  # noqa: F401  (load DLLs before torch)
try:
    import torch as _torch_preload  # noqa: F401
except Exception:
    pass

import pandas as pd

import cache
from config import (RESULTS_DIR, MAX_CLAIMS, TRANSFORMER_MODELS,
                    FUSION_DISPLAY_NAME, FUSION_ABLATION_DISPLAY_NAME)
from data_loader import load_splits, xy
from eda import run_eda
from classical_models import train_classical_models
from bilstm_model import train_bilstm
from evaluation import (
    compute_metrics, plot_confusion_matrix,
    plot_comparison_bar, plot_radar_chart, ablation_language, ablation_length,
)
from sklearn.metrics import classification_report


def parse_args():
    p = argparse.ArgumentParser(description="Poly-FEVER bn+en hallucination detection")
    p.add_argument("--max-claims", type=int, default=None,
                   help="cap unique claims (overrides POLYFEVER_MAX_CLAIMS)")
    p.add_argument("--skip-transformers", action="store_true")
    p.add_argument("--no-bilstm", action="store_true")
    p.add_argument("--no-eda", action="store_true")
    p.add_argument("--models", nargs="+", default=None,
                   help=f"transformer subset: {list(TRANSFORMER_MODELS)}")
    p.add_argument("--no-fusion", action="store_true",
                   help="skip the fusion detector (our proposed model)")
    p.add_argument("--only-fusion", action="store_true",
                   help="train/evaluate only the fusion detector (skip the baselines)")
    return p.parse_args()


def section(title):
    print(f"\n{'=' * 62}\n  {title}\n{'=' * 62}\n", flush=True)


def main():
    args = parse_args()
    t0 = time.time()
    max_claims = args.max_claims if args.max_claims is not None else MAX_CLAIMS

    section("STEP 1 — LOAD, MAP LABELS, LEAKAGE-FREE SPLIT")
    train_df, test_df = load_splits(max_claims=max_claims)
    X_train, y_train = xy(train_df)
    X_test, y_test = xy(test_df)                # aligned to test_df row order
    groups = train_df["id"].to_numpy()          # for leakage-free val split
    fp = cache.fingerprint(test_df)             # resume key for this exact test set

    if not args.no_eda:
        section("STEP 2 — EDA")
        run_eda(train_df)

    results = []            # one metric row per model
    preds_by_model = {}     # {name: test predictions} -> powers plots + ablations

    def finalize(name, preds):
        """Turn a model's test predictions into every downstream artefact.
        Identical whether `preds` were just computed or loaded from the cache."""
        results.append(compute_metrics(y_test, preds, model_name=name))
        plot_confusion_matrix(y_test, preds, name)
        print(classification_report(y_test, preds,
              target_names=["Hallucinated", "Correct"], digits=4, zero_division=0))
        preds_by_model[name] = preds
        # incremental save: a later-model crash never loses earlier results
        pd.DataFrame(results).set_index("Model").round(4).to_csv(
            os.path.join(RESULTS_DIR, "model_comparison.csv"))

    def run_model(name, train_fn):
        """Resume-aware: reuse cached test predictions when this exact test set
        was already scored for `name`, else train, predict, and cache."""
        if cache.has(name, fp):
            print(f"\n  [resume] {name}: cached predictions found — skipping training.", flush=True)
            preds = cache.load(name, fp)
        else:
            mdl = train_fn()
            preds = mdl.predict(X_test)
            cache.save(name, preds, fp)
            # Free VRAM before the next model loads. Matters most for the two
            # fusion variants, which each hold two encoders plus a checkpoint.
            if hasattr(mdl, "release"):
                mdl.release()
            del mdl
        finalize(name, preds)

    if not args.only_fusion:
        section("STEP 3 — CLASSICAL (LR + SVM)")
        classical_names = ["Logistic Regression", "SVM"]
        if all(cache.has(n, fp) for n in classical_names):
            for n in classical_names:
                print(f"\n  [resume] {n}: cached predictions found — skipping training.", flush=True)
                finalize(n, cache.load(n, fp))
        else:
            for n, mdl in train_classical_models(X_train, y_train).items():
                if cache.has(n, fp):
                    preds = cache.load(n, fp)
                else:
                    preds = mdl.predict(X_test)
                    cache.save(n, preds, fp)
                finalize(n, preds)

    if not args.no_bilstm and not args.only_fusion:
        section("STEP 4 — BiLSTM")
        run_model("BiLSTM", lambda: train_bilstm(X_train, y_train, groups=groups))

    if not args.skip_transformers and not args.only_fusion:
        section("STEP 5 — TRANSFORMERS (RoBERTa, DeBERTa, BanglaBERT)")
        from transformer_models import TransformerWrapper

        def fit_transformer(model_key):
            wrapper = TransformerWrapper(TRANSFORMER_MODELS[model_key], model_key)
            wrapper.fit(X_train, y_train, groups=groups)
            return wrapper

        keys = args.models if args.models else list(TRANSFORMER_MODELS)
        for name in keys:
            try:
                run_model(name, lambda name=name: fit_transformer(name))
            except Exception as e:
                # one model failing (e.g. OOM) must not sink the whole run;
                # nothing is cached for it, so a rerun retries just this model.
                print(f"  [WARNING] {name} failed: {e}", flush=True)
    elif not args.only_fusion:
        print("\n[Skipping transformer models]\n", flush=True)

    if not args.no_fusion:
        section("STEP 5b — FUSION DETECTORS (BanglaBERT + XLM-R, OURS)")
        from fusion_model import train_fusion
        # (display name, gated_bottleneck). The proposed model trains FIRST and the
        # ablation second, so a run that is cut short loses the optional ablation
        # rather than the headline model.
        for vname, bottleneck in ((FUSION_DISPLAY_NAME, True),
                                  (FUSION_ABLATION_DISPLAY_NAME, False)):
            try:
                run_model(vname, lambda v=vname, b=bottleneck: train_fusion(
                    X_train, y_train, groups=groups,
                    display_name=v, gated_bottleneck=b))
            except Exception as e:
                # nothing is cached on failure, so a rerun retries just this variant.
                print(f"  [WARNING] {vname} failed: {e}", flush=True)

    section("STEP 6 — COMPARISON & PLOTS")
    results_df = pd.DataFrame(results).set_index("Model").round(4)
    results_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))
    print(results_df.to_string(), flush=True)
    if not results_df.empty:
        plot_comparison_bar(results_df)
        plot_radar_chart(results_df)

    section("STEP 7 — ABLATIONS")
    ablation_language(preds_by_model, test_df)
    ablation_length(preds_by_model, test_df)

    section("SUMMARY")
    print(f"Runtime: {(time.time() - t0) / 60:.1f} min", flush=True)
    if not results_df.empty:
        best = results_df["F1-Score"].idxmax()
        print(f"Best F1 (hallucinated class): {best} = {results_df.loc[best, 'F1-Score']:.4f}")
    print(f"Results in: {os.path.abspath(RESULTS_DIR)}")


def _hard_exit(code=0):
    """Exit with an honest exit code on Windows.

    A normal interpreter shutdown (and os._exit) calls ExitProcess(), which still
    runs every loaded DLL's DLL_PROCESS_DETACH. Some native deps here (sentencepiece
    for DeBERTa, cuDNN) fault during that teardown, turning a fully-successful,
    fully-written run into a spurious 0xC0000409 (-1073740791) exit code — which
    would make the launcher mis-report success as failure. TerminateProcess() ends
    the process immediately WITHOUT running DLL teardown, so the code we pass is the
    code the OS actually reports. Every artefact (CSVs, PNGs, prediction caches) is
    written and flushed synchronously during main(), so nothing is lost here."""
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.TerminateProcess(
            ctypes.windll.kernel32.GetCurrentProcess(), code)
    os._exit(code)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        _hard_exit(1)
    print("[done] pipeline complete — all results written.", flush=True)
    _hard_exit(0)
