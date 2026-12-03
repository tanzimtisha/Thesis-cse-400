"""Turn the finished benchmark CSVs into paper-ready LaTeX tables and figures.

Reads model_comparison.csv / ablation_language.csv / ablation_length.csv from a
results folder and writes booktabs tables into the report build folder, plus a
copy of every figure the report needs. Run by finish_all.ps1 once training ends,
but safe to run on its own:

    python make_tables.py                      # newest complete results folder
    python make_tables.py --results-dir results
"""
import argparse
import os
import re
import shutil

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# Everything generated lands in its own subfolder so it can never overwrite a
# hand-made figure sitting next to the report source.
REPORT_DIR = os.path.abspath(os.path.join(HERE, "..", "paper", "report_build", "generated"))

# Figures the report pulls in; copied next to the .tex so \includegraphics resolves.
FIGURES = [
    "eda_overview.png", "model_comparison_bar.png", "radar_chart.png",
    "ablation_language.png", "ablation_length.png",
]

METRICS = ["Accuracy", "Precision", "Recall", "F1-Score", "MacroF1"]


def _model_count(d):
    """How many models a results folder actually reports, or -1 if incomplete.
    A folder only counts as usable when all three CSVs are present."""
    needed = ("model_comparison.csv", "ablation_language.csv", "ablation_length.csv")
    if not all(os.path.exists(os.path.join(d, f)) for f in needed):
        return -1
    try:
        return len(pd.read_csv(os.path.join(d, "model_comparison.csv")))
    except Exception:
        return -1


def pick_results_dir(explicit=None):
    """Choose the results folder that yields the most complete paper.

    Ranked by how many models the folder reports, NOT by folder name. Picking
    'newest' would silently drop the proposed fusion detector from the paper
    whenever a rerun folder has finished its baselines but not yet our model.
    Ties go to the later (newer) candidate.
    """
    if explicit:
        return os.path.join(HERE, explicit)
    best, best_n = None, 0
    for cand in ("results", "results_v2"):
        d = os.path.join(HERE, cand)
        n = _model_count(d)
        if n >= best_n and n > 0:
            best, best_n = d, n
    return best or os.path.join(HERE, "results")

def tex_escape(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def split_tagged(df, tags):
    """ablation CSVs use 'Model [EN]' rows -> wide frame indexed by model."""
    rows = {}
    for name, r in df.set_index("Model").iterrows():
        m = re.match(r"^(.*?)\s*\[(.+?)\]$", str(name))
        if not m:
            continue
        model, tag = m.group(1).strip(), m.group(2).strip()
        if tag in tags:
            rows.setdefault(model, {})[tag] = r["MacroF1"]
    wide = pd.DataFrame(rows).T
    keep = [t for t in tags if t in wide.columns]
    return wide.dropna(subset=keep, how="any") if keep else wide


def comparison_table(df):
    df = df.set_index("Model")[METRICS].astype(float)
    df = df.sort_values("MacroF1", ascending=False)
    best = df["MacroF1"].idxmax()
    lines = [
        r"\begin{table}[!h]", r"\centering",
        r"\caption{Test set performance of every detector on the Bangla and English "
        r"portion of Poly-FEVER. Precision, recall and F1 are reported for the "
        r"hallucinated class, macro F1 averages both classes, and the best macro F1 "
        r"is shown in bold.}",
        r"\label{tab:results}", r"\small",
        r"\begin{tabular}{l r r r r r}", r"\toprule",
        r"\textbf{Model} & \textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} "
        r"& \textbf{F1} & \textbf{Macro F1} \\",
        r"\midrule",
    ]
    for name, r in df.iterrows():
        label = tex_escape(name)
        if name == best:
            label = r"\textbf{" + label + "}"
            cells = " & ".join(r"\textbf{" + format(r[m], ".4f") + "}" for m in METRICS)
        else:
            cells = " & ".join(format(r[m], ".4f") for m in METRICS)
        lines.append(label + " & " + cells + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def gap_table(wide, a, b, caption, label, head_a, head_b):
    wide = wide.copy()
    wide["gap"] = wide[a] - wide[b]
    wide = wide.sort_values("gap", ascending=False)
    lines = [
        r"\begin{table}[!h]", r"\centering",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}", r"\small",
        r"\begin{tabular}{l r r r}", r"\toprule",
        r"\textbf{Model} & \textbf{" + head_a + r"} & \textbf{" + head_b +
        r"} & \textbf{Gap} \\",
        r"\midrule",
    ]
    for name, r in wide.iterrows():
        lines.append("{} & {:.4f} & {:.4f} & {:+.4f} {}".format(
            tex_escape(name), r[a], r[b], r["gap"], r"\\"))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None,
                    help="results folder to read (default: newest complete one)")
    ap.add_argument("--out-dir", default=REPORT_DIR)
    args = ap.parse_args()

    rd = pick_results_dir(args.results_dir)
    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)
    print("[tables] reading : " + rd)
    print("[tables] writing : " + out)

    blocks, missing = [], []

    comp = os.path.join(rd, "model_comparison.csv")
    if os.path.exists(comp):
        df = pd.read_csv(comp)
        blocks.append("% ---- main results ----\n" + comparison_table(df))
        print("[tables] model_comparison.csv  -> {} models".format(len(df)))
    else:
        missing.append("model_comparison.csv")

    lang = os.path.join(rd, "ablation_language.csv")
    if os.path.exists(lang):
        wide = split_tagged(pd.read_csv(lang), ("EN", "BN"))
        if not wide.empty:
            blocks.append("% ---- language ablation ----\n" + gap_table(
                wide, "EN", "BN",
                "Macro F1 by language on the test set. A positive gap means the model "
                "is better on English claims than on Bangla claims.",
                "tab:abl_lang", "English", "Bangla"))
            print("[tables] ablation_language.csv -> {} models".format(len(wide)))
    else:
        missing.append("ablation_language.csv")

    length = os.path.join(rd, "ablation_length.csv")
    if os.path.exists(length):
        wide = split_tagged(pd.read_csv(length), ("Short", "Long"))
        if not wide.empty:
            blocks.append("% ---- length ablation ----\n" + gap_table(
                wide, "Short", "Long",
                "Macro F1 by claim length, split at the median word count of the test "
                "set. A positive gap means the model handles short claims better than "
                "long ones.",
                "tab:abl_len", "Short", "Long"))
            print("[tables] ablation_length.csv   -> {} models".format(len(wide)))
    else:
        missing.append("ablation_length.csv")

    header = ("% Auto-generated by make_tables.py -- do not edit by hand.\n"
              "% Source: " + rd + "\n"
              "% Rebuild: python make_tables.py\n\n")
    # One file per table as well, so the report can place each table in its own
    # section instead of dumping all three at a single \input.
    for block in blocks:
        tag = block.split("\n", 1)[0]
        part = {"% ---- main results ----": "table_main.tex",
                "% ---- language ablation ----": "table_language.tex",
                "% ---- length ablation ----": "table_length.tex"}.get(tag)
        if part:
            with open(os.path.join(out, part), "w", encoding="utf-8") as f:
                f.write(header + block + "\n")
    dest = os.path.join(out, "results_tables.tex")
    with open(dest, "w", encoding="utf-8") as f:
        f.write(header + "\n\n".join(blocks) + "\n")
    print("[tables] wrote " + dest)

    copied = 0
    cms = [f for f in os.listdir(rd) if f.startswith("cm_") and f.endswith(".png")]
    for fn in FIGURES + cms:
        src = os.path.join(rd, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out, fn))
            copied += 1
    print("[tables] copied {} figures into the report folder".format(copied))

    if missing:
        print("[tables] WARNING - not found in {}: {}".format(rd, ", ".join(missing)))
        print("[tables] (re-run the pipeline; ablations are written in STEP 7)")
    else:
        print("[tables] all inputs present.")


if __name__ == "__main__":
    main()
