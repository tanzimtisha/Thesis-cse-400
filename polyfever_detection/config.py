"""Central configuration — Poly-FEVER bn+en hallucination-detection benchmark.

Project: "Detecting Hallucinations in GPT-Style Responses: A Bilingual Bangla &
English Benchmark" (UAP CSE). Base paper: HaluEval (Li et al., EMNLP 2023).
Dataset: Poly-FEVER (Zhang et al., 2025, arXiv:2503.16541).
"""
import os

# ── Dataset ──────────────────────────────────────────────────────────────────
HF_DATASET  = "HanzhiZhang/Poly-FEVER"
HF_FILENAME = "Poly-FEVER.tsv"

# The bn + en subset (the brief's scope). 'en' is the FEVER original;
# 'bn' is Google-machine-translated (a stated, honest caveat).
LANGUAGES = ["en", "bn"]

# Poly-FEVER stores Label as true/false == FEVER SUPPORTS/REFUTES.
#   true  = SUPPORTS = factually correct  -> 1
#   false = REFUTES  = hallucinated/false -> 0   (the detection "positive" class)
LABEL_MAP = {"true": 1, "false": 0}

# Optional cap on the number of unique CLAIMS used — for fast dev/smoke runs.
# None = full dataset (~77.9k claims -> ~155k bn+en examples).
# Override without editing the file:  set env  POLYFEVER_MAX_CLAIMS=4000
_mc = os.environ.get("POLYFEVER_MAX_CLAIMS", "").strip()
MAX_CLAIMS = int(_mc) if _mc else None

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR      = "data"
# RESULTS_DIR is env-overridable so a smoke/dev run can write to an isolated
# folder (e.g. POLYFEVER_RESULTS_DIR=results_smoke) without clobbering the real
# full-run results or its resumable predictions cache.
RESULTS_DIR   = (os.environ.get("POLYFEVER_RESULTS_DIR", "").strip() or "results")
MODELS_DIR    = "saved_models"
# Per-model test-set predictions live here; their presence is what lets an
# interrupted run resume by skipping already-trained models (see cache.py).
PREDS_DIR     = os.path.join(RESULTS_DIR, "preds")
CACHE_PARQUET = os.path.join(DATA_DIR, "polyfever_bn_en_long.parquet")

# ── Split / reproducibility ──────────────────────────────────────────────────
TEST_SIZE    = 0.25    # fraction of unique claims held out, stratified by label
VAL_SIZE     = 0.15    # fraction of train claims used for transformer early-stop
RANDOM_SEED  = 42
MAX_TEXT_LEN = 128

# ── Classical (TF-IDF + LR / SVM) ────────────────────────────────────────────
TFIDF_MAX_FEATURES = 50000
TFIDF_NGRAM_RANGE  = (1, 2)

# ── BiLSTM ───────────────────────────────────────────────────────────────────
BILSTM_VOCAB_SIZE = 30000
BILSTM_EMBED_DIM  = 128
BILSTM_HIDDEN_DIM = 256
BILSTM_DROPOUT    = 0.3
BILSTM_EPOCHS     = 12
BILSTM_BATCH_SIZE = 64
BILSTM_LR         = 1e-3

# ── Early stopping (shared by BiLSTM, transformers, fusion) ──────────────────
# The v1 run capped every neural model at 5-6 epochs and NONE of them early-
# stopped: BanglaBERT (0.6347->0.6378->0.6391) and the fusion detector
# (0.6065->...->0.6343) were both still improving when they hit the cap, so the
# benchmark compared under-trained models. Epoch caps are now generous and
# early stopping — not the cap — is what ends training.
# Patience is 3 rather than 2 because validation macro-F1 genuinely dips for a
# single epoch and recovers (DeBERTa at epoch 2, BanglaBERT at epoch 4); at a
# 12-epoch budget, patience 2 risks killing a model mid-dip.
EARLY_STOP_PATIENCE = 3

# ── Transformers ─────────────────────────────────────────────────────────────
TRANSFORMER_MAX_LEN    = 128
TRANSFORMER_BATCH_SIZE = 32
TRANSFORMER_EPOCHS     = 12      # cap; early stopping ends training in practice
TRANSFORMER_LR         = 2e-5

TRANSFORMER_MODELS = {
    "RoBERTa":    "distilroberta-base",
    "DeBERTa":    "microsoft/deberta-v3-small",
    "BanglaBERT": "csebuetnlp/banglabert",
    # The fusion detector's multilingual encoder, evaluated on its own. Without it
    # the fusion can only be compared against one of its two components, and the
    # language router (router.py) has no matched English-side model.
    "XLM-R":      "xlm-roberta-base",
}

# Per-model optimisation overrides: (lr, adamw_eps, warmup_ratio).
# DeBERTa-v3 needs a lower LR + higher eps to avoid NaN loss.
TRANSFORMER_MODEL_CONFIG = {
    "RoBERTa":    (2e-5, 1e-8, 0.10),
    "DeBERTa":    (1e-5, 1e-6, 0.20),
    "BanglaBERT": (2e-5, 1e-8, 0.10),
    "XLM-R":      (2e-5, 1e-8, 0.10),   # same recipe as the fusion's encoder LR
}

# Restrict a model to a language subset (None = all languages = identical input).
# Kept at None to honour the brief's "identical input" requirement; the
# per-language ablation is where an English-only model's Bangla weakness shows
# up honestly rather than by hiding Bangla from it at train time.
TRANSFORMER_LANG_FILTER = {
    "RoBERTa":    None,
    "DeBERTa":    None,
    "BanglaBERT": None,
    "XLM-R":      None,
}

# ── Fusion detector (OUR proposed model) ─────────────────────────────────────
# A bilingual dual-encoder: each claim is encoded by BanglaBERT (Bangla
# specialist) AND a strong multilingual encoder (the general/"world" detector);
# a language-gate — conditioned on the claim's script-detected language — decides
# how much to trust each, then a head predicts. Both encoders are fine-tuned, so
# it fuses task-adapted signals rather than frozen features and can beat the
# individual baselines. Self-contained: language is detected from Unicode script
# (Bengali block vs Latin), not read from the dataset.
FUSION_BANGLA_MODEL = "csebuetnlp/banglabert"   # Bangla specialist encoder
FUSION_MULTI_MODEL  = "xlm-roberta-base"        # strong multilingual encoder
FUSION_DISPLAY_NAME = "Fusion"                  # name shown in results (ours)
FUSION_PROJ_DIM     = 256
FUSION_LANG_DIM     = 32
FUSION_MAX_LEN      = 128     # kept equal to TRANSFORMER_MAX_LEN — identical input
FUSION_BATCH_SIZE   = 16      # two encoders in memory; drop to 8 on CUDA OOM
FUSION_EPOCHS       = 12      # cap; early stopping ends training in practice
FUSION_LR           = 2e-5    # pretrained encoders

# Freshly-initialised layers (projections, language embedding, gate, head) need a
# far larger step size than the pretrained encoders: at the encoders' 2e-5 they
# barely move, which is one reason the v1 gate never learned anything.
FUSION_HEAD_LR      = 1e-3

# The v1 gate was conditioned only on a 2-valued language embedding AND the head
# was additionally fed the raw z_b/z_m, so the gate was redundant and collapsed to
# a 50/50 mix (measured: bn=0.491, en=0.507 — very slightly backwards). The gate is
# now conditioned on content as well as language, and FUSION_GATED_BOTTLENECK
# controls whether the head may bypass it:
#   True  -> head sees [gated ; lang]        (proposed model: gate is load-bearing)
#   False -> head sees [z_b ; z_m ; gated ; lang]   (v1 behaviour, kept as ablation)
FUSION_GATED_BOTTLENECK       = True
FUSION_ABLATION_DISPLAY_NAME  = "Fusion-NoGate"  # bypass variant, for the ablation

for _d in (DATA_DIR, RESULTS_DIR, MODELS_DIR, PREDS_DIR):
    os.makedirs(_d, exist_ok=True)
