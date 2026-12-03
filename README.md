# Thesis-cse-400

**Detecting Hallucinations in GPT Style Responses: A Bilingual Bangla and English Benchmark**

CSE 400 Final Year Design Project, Department of CSE, University of Asia Pacific.

Team: Md. Sufi Ahmed Sium (22201066), Sumayea Akter Samia (22201075), Tanzim Tabia (22201080)
Supervisor: Faria Zarin Subah. Co-supervisor: Rashik Rahman.

## Project summary
We train and compare ten hallucination detectors on the English and Bangla claims of the
Poly-FEVER benchmark (155,163 examples, claim level split: 116,370 train / 38,793 test).
Each detector reads only a single claim and labels it as correct or hallucinated.

| Model | Macro F1 |
|---|---|
| **BanglaBERT** | **0.6416** |
| Fusion (BanglaBERT + XLM-R, language gated) | 0.6409 |
| Router (upper bound) | 0.6386 |
| Fusion-NoGate | 0.6370 |
| DeBERTa | 0.6300 |
| XLM-R | 0.6226 |
| Logistic Regression | 0.6116 |
| SVM | 0.6026 |
| BiLSTM | 0.5961 |
| RoBERTa | 0.5831 |

Fusion and BanglaBERT are tied (McNemar p = 1.00). English-only tokenizers lose most on
Bangla: RoBERTa truncates 92.7% of Bangla claims, giving a 0.136 language gap.

## Files
| File | Content |
|---|---|
| `CSE400_Final_Report.pdf` | Full project report |
| `overall_metrics_all_models.csv` | Accuracy, precision, recall, F1, macro F1 of every model |
| `language_ablation_english_vs_bangla.csv` | Macro F1 by language and the language gap |
| `length_ablation_short_vs_long.csv` | Macro F1 on short and long claims |
| `tokenizer_statistics.csv` | Tokens per word and truncation for each tokenizer |
| `confusion_matrix_*.png` | Confusion matrix of each model on the test set |
| `model_comparison_bar_chart.png`, `model_comparison_radar_chart.png` | All models compared |
| `language_ablation_bar_chart.png`, `length_ablation_bar_chart.png` | Ablation charts |
| `language_gap.pdf`, `macro_f1_confidence_intervals.pdf` | Language gap and bootstrap intervals |
| `dataset_eda_overview.png` | Dataset exploration |
| `report_source/` | LaTeX source of the report: `main.tex`, `chapters/` (all chapters, appendices and `references.tex` with the 99 references), `generated/` tables and figures, `images/` |

## Rebuild the report
```
cd report_source
pdflatex main.tex
pdflatex main.tex
pdflatex main.tex
```
