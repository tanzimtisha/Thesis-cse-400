"""Baseline run — the brief's mandated FIRST coding step:
load Poly-FEVER bn+en -> map labels -> leakage-free split -> train one baseline
detector (Logistic Regression; optionally SVM) and report metrics overall and
per language. Deliberately sklearn-only (no torch / matplotlib) so the data
layer can be verified end-to-end in seconds before the full suite is run.

Usage:
    python run_baseline.py --max-claims 5000      # fast smoke test
    python run_baseline.py --svm                  # full data, LR + SVM
"""
import sys
import io
import argparse

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
)

from config import MAX_CLAIMS
from data_loader import load_splits, xy, language_test_splits
from classical_models import train_classical_models

POS = 0  # positive class for detection = hallucinated (label 0)


def _row(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[POS], average=None, zero_division=0)
    print(f"    {name:10s} n={len(y_true):>7,}  acc={acc:.4f}  "
          f"hallucinated[P/R/F1]={p[0]:.4f}/{r[0]:.4f}/{f[0]:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-claims", type=int, default=None,
                    help="cap unique claims (overrides POLYFEVER_MAX_CLAIMS)")
    ap.add_argument("--svm", action="store_true", help="also train Linear SVM")
    args = ap.parse_args()

    max_claims = args.max_claims if args.max_claims is not None else MAX_CLAIMS

    train_df, test_df = load_splits(max_claims=max_claims)
    X_train, y_train = xy(train_df)
    X_test, y_test = xy(test_df)
    lang_splits = language_test_splits(test_df)

    which = ("Logistic Regression", "SVM") if args.svm else ("Logistic Regression",)
    models = train_classical_models(X_train, y_train, which=which)

    print("\n=== TEST METRICS (positive class = hallucinated / label 0) ===")
    for name, mdl in models.items():
        print(f"[{name}]")
        _row("overall", y_test, mdl.predict(X_test))
        for lang, (Xl, yl) in lang_splits.items():
            _row(lang, yl, mdl.predict(Xl))

    first = next(iter(models))
    print(f"\nclassification_report — {first} (overall test):")
    print(classification_report(
        y_test, models[first].predict(X_test),
        target_names=["Hallucinated(0)", "Correct(1)"], digits=4))


if __name__ == "__main__":
    main()
