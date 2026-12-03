"""Metrics, comparison tables, and the cross-lingual / length ablations.

Detection convention: label 0 = hallucinated (the positive class we care about
catching), label 1 = correct. Plotting uses matplotlib only (no seaborn)."""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

from config import RESULTS_DIR

LABEL_NAMES = ["Hallucinated (0)", "Correct (1)"]
POS_LABEL = 0  # detection positive class = hallucinated


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def compute_metrics(y_true, y_pred, model_name="Model"):
    return {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0),
        "MacroF1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def plot_confusion_matrix(y_true, y_pred, model_name, save=True):
    plt = _plt()
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=LABEL_NAMES, rotation=15)
    ax.set_yticks([0, 1], labels=LABEL_NAMES)
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix: {model_name}")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, f"cm_{model_name.replace(' ', '_')}.png")
        plt.savefig(path, dpi=150)
        print(f"  Saved: {path}")
    plt.close()


def evaluate_all(models_dict, X_test, y_test):
    rows = []
    for name, model in models_dict.items():
        print(f"Evaluating {name}...", flush=True)
        y_pred = model.predict(X_test)
        rows.append(compute_metrics(y_test, y_pred, model_name=name))
        plot_confusion_matrix(y_test, y_pred, name)
        print(classification_report(
            y_test, y_pred, target_names=["Hallucinated", "Correct"],
            digits=4, zero_division=0))
    results_df = pd.DataFrame(rows).set_index("Model").round(4)
    print("\n=== MODEL COMPARISON (test) ===")
    print(results_df.to_string())
    results_df.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))
    return results_df


def plot_comparison_bar(results_df):
    plt = _plt()
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 5), sharey=True)
    for ax, metric in zip(axes, metrics):
        vals = results_df[metric].sort_values(ascending=False)
        colors = plt.cm.Blues(np.linspace(0.45, 0.9, len(vals)))
        bars = ax.barh(vals.index, vals.values, color=colors)
        ax.set_xlim(0, 1.05)
        ax.invert_yaxis()
        ax.set_title(metric, fontweight="bold")
        for bar, v in zip(bars, vals.values):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=8)
    plt.suptitle("Model Comparison: Bangla and English Hallucination Detection",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "model_comparison_bar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_radar_chart(results_df):
    from math import pi
    plt = _plt()
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    angles = [n / float(len(metrics)) * 2 * pi for n in range(len(metrics))]
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    colors = plt.cm.tab10(np.linspace(0, 1, len(results_df)))
    for (model, row), color in zip(results_df.iterrows(), colors):
        vals = row[metrics].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=model, color=color)
        ax.fill(angles, vals, alpha=0.1, color=color)
    ax.set_xticks(angles[:-1], labels=metrics)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    ax.set_title("Model Performance Radar", fontweight="bold", y=1.1)
    path = os.path.join(RESULTS_DIR, "radar_chart.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def ablation_language(preds_by_model, test_df):
    """English-vs-Bangla ablation. Each model's cached test predictions are
    sliced by the language column, so English vs Bangla holds the *content*
    constant (parallel claims, same held-out ids) and isolates language.
    preds_by_model = {model_name: preds aligned to test_df row order}."""
    print("\n=== ABLATION: language (English vs Bangla) ===")
    y = test_df["label"].to_numpy().astype(int)
    languages = test_df["language"].to_numpy()
    rows = []
    for lang in sorted(set(languages)):
        mask = languages == lang
        if mask.sum() < 10:
            continue
        for name, preds in preds_by_model.items():
            rows.append(compute_metrics(
                y[mask], np.asarray(preds)[mask],
                model_name=f"{name} [{lang.upper()}]"))
    if rows:
        abl = pd.DataFrame(rows).set_index("Model").round(4)
        print(abl.to_string())
        abl.to_csv(os.path.join(RESULTS_DIR, "ablation_language.csv"))
        _ablation_bar(abl, "F1-Score", "Ablation: F1 by Language", "ablation_language.png")
    return rows


def ablation_length(preds_by_model, test_df):
    """Short-vs-long ablation from cached predictions, split at the median claim
    word-length. preds_by_model = {model_name: preds aligned to test_df rows}."""
    print("\n=== ABLATION: claim length (short vs long) ===")
    lengths = test_df["text"].apply(lambda t: len(str(t).split())).to_numpy()
    median_len = np.median(lengths)
    masks = [("Short", lengths <= median_len), ("Long", lengths > median_len)]
    y = test_df["label"].to_numpy().astype(int)
    rows = []
    for name, preds in preds_by_model.items():
        p = np.asarray(preds)
        for label, mask in masks:
            if mask.sum() < 10:
                continue
            rows.append(compute_metrics(
                y[mask], p[mask], model_name=f"{name} [{label}]"))
    if rows:
        abl = pd.DataFrame(rows).set_index("Model").round(4)
        print(abl.to_string())
        abl.to_csv(os.path.join(RESULTS_DIR, "ablation_length.csv"))
        _ablation_bar(abl, "F1-Score", "Ablation: F1 by Claim Length", "ablation_length.png")
    return rows


def _ablation_bar(df, metric, title, filename):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.4 + 1)))
    vals = df[metric].sort_values(ascending=True)
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(vals)))
    bars = ax.barh(vals.index, vals.values, color=colors)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel(metric)
    ax.set_title(title, fontweight="bold")
    for bar, v in zip(bars, vals.values):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()
