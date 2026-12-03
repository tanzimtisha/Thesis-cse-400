# Poly-FEVER bn+en Hallucination-Detection Benchmark — Design

Engineering design for the coding half of *"Detecting Hallucinations in GPT-Style
Responses: A Bilingual Bangla & English Benchmark"* (UAP CSE). It implements the
**v2 positioning brief** (`Defence/paper/gap_analysis/Base_Paper_Methodology_Contribution_v2.pdf`),
which is the authoritative spec.

## Contribution (from the brief)
First **detection-model** benchmark for Bangla–English hallucination on **real**
Poly-FEVER claims — a fair, leakage-free comparison of three model families,
lightweight, offline and reproducible. (Poly-FEVER and BenHalluEval only
*evaluate generators*; we build dedicated *detectors*.)

## Task
Binary claim classification from **claim text alone** (no evidence / retrieval —
the "identical input" every model shares):
`REFUTES/false → 0` (hallucinated, positive class) · `SUPPORTS/true → 1` (correct).

## Data — Poly-FEVER (`HanzhiZhang/Poly-FEVER`, arXiv:2503.16541)
One TSV, one row per claim, dense/parallel across 11 languages
(`ID, Label, Topic Distribution, en, zh-CN, hi, ar, bn, ja, ko, ta, th, ka, am`).

**Reality check vs the brief** (verified against the downloaded file):
- **77,973 claims *per language*** (each claim exists in all 11 languages), **not
  ~7,000/language** — that figure came from `77,973 / 11` assuming a long format;
  the file is dense. bn+en therefore yields **~155k examples** (77,595 usable
  after cleaning), not ~14k. *The paper's "~7,000 per language" must be corrected.*
- `Label` values are literally `true` / `false` (= FEVER SUPPORTS / REFUTES).
  Balance ≈ **60% correct / 40% hallucinated**.
- `datasets.load_dataset()` **OOMs** on this 245 MB TSV (CSV backend + malformed
  quotes). We read the raw TSV with `QUOTE_NONE` + `on_bad_lines="skip"`,
  deterministically dropping ~0.5% malformed rows (embedded tabs/quotes).

## Pipeline (mirrors the proven `4-1(2)` pilot; new data layer)
```
data_loader.py   raw TSV -> clean long frame [id, language, text, label]
                 -> id-level leakage-free split -> (X, y) + per-language splits
classical_models TF-IDF (1-2 gram) -> LogisticRegression, LinearSVC  (class-balanced)
bilstm_model     2-layer BiLSTM, class-weighted loss, unicode tokeniser (Bangla-safe)
transformer_models  RoBERTa (distilroberta-base), DeBERTa (deberta-v3-small),
                    BanglaBERT (csebuetnlp/banglabert); single-claim input,
                    group-aware val split, bf16 autocast
evaluation.py    metrics (Acc/P/R/F1 on class 0 + macro-F1), confusion matrices,
                 comparison bar/radar, language & length ablations
eda.py           label / language / length overview figure
main.py          orchestrates all of the above
```

### Leakage-free protocol (the core correctness property)
Split is on **claim `id`**, stratified by label. Because a claim's en and bn
versions share one `id`, they always land on the **same** side — no claim (in any
language) is shared between train and test. The transformer early-stopping
validation split is **also** id-grouped. Per-language test sets are the *same*
held-out claims → English-vs-Bangla holds content constant, isolating language.

## Reproducibility / run modes
- `seed = 42` everywhere; cleaned long frame cached to `data/…parquet`.
- `POLYFEVER_MAX_CLAIMS` env or `--max-claims N` caps unique claims for fast dev
  runs; unset = full ~155k.
- Full run needs a GPU (present: RTX 5060 Ti, bf16). Classical+BiLSTM run in
  minutes; the three transformers on the full set are a multi-hour job.

## Honest caveats (to state in the paper)
Bangla is Google-machine-translated; text-only factuality is hard (classical
models sit near the 60% majority rate — the intended floor that world-knowledge
transformers should beat); ~0.5% of rows dropped as malformed; DeBERTa-v3 is an
English model, so its Bangla numbers in the ablation are expected to be weak.
