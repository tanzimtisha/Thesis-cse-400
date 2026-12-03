"""Exploratory data analysis over the Poly-FEVER bn+en long frame
[id, language, text, label]. Emits a 4-panel overview PNG and prints stats."""
import os

import numpy as np

from config import RESULTS_DIR


def run_eda(df):
    print("\n=== EXPLORATORY DATA ANALYSIS ===")
    print(f"Total examples: {len(df):,} | unique claims: {df['id'].nunique():,}")
    print(f"Label distribution (0=hallucinated, 1=correct):\n"
          f"{df['label'].value_counts().sort_index().to_string()}")
    print(f"Language distribution:\n{df['language'].value_counts().to_string()}")

    df = df.copy()
    df["len"] = df["text"].apply(lambda x: len(str(x).split()))
    print("\nClaim word-length by language:")
    print(df.groupby("language")["len"].describe()[["mean", "50%", "max"]].round(1).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Label distribution
    ax = axes[0, 0]
    counts = df["label"].value_counts().sort_index()
    ax.bar(["Hallucinated (0)", "Correct (1)"],
           [counts.get(0, 0), counts.get(1, 0)],
           color=["#e74c3c", "#2ecc71"], edgecolor="black")
    ax.set_title("Label Distribution", fontweight="bold")
    ax.set_ylabel("Count")
    for i, v in enumerate([counts.get(0, 0), counts.get(1, 0)]):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontweight="bold")

    # Language distribution
    ax = axes[0, 1]
    lc = df["language"].value_counts()
    ax.pie(lc.values, labels=[s.upper() for s in lc.index],
           autopct="%1.1f%%", colors=plt.cm.Set2.colors[:len(lc)])
    ax.set_title("Language Distribution", fontweight="bold")

    # Claim length distribution by language
    ax = axes[1, 0]
    for lang, color in zip(df["language"].unique(), ["#3498db", "#9b59b6", "#e67e22"]):
        ax.hist(df[df["language"] == lang]["len"], bins=40, alpha=0.6,
                label=lang.upper(), color=color, edgecolor="black")
    ax.set_title("Claim Length by Language (words)", fontweight="bold")
    ax.set_xlabel("Word count")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, min(120, df["len"].max()))
    ax.legend()

    # Claim length by label
    ax = axes[1, 1]
    for label, color, name in [(0, "#e74c3c", "Hallucinated"), (1, "#2ecc71", "Correct")]:
        ax.hist(df[df["label"] == label]["len"], bins=40, alpha=0.6,
                label=name, color=color, edgecolor="black")
    ax.set_title("Claim Length by Label (words)", fontweight="bold")
    ax.set_xlabel("Word count")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, min(120, df["len"].max()))
    ax.legend()

    plt.suptitle("Poly-FEVER bn+en: Dataset EDA", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "eda_overview.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()
    return df
