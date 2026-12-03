"""Fusion detector — OUR proposed model.

A bilingual dual-encoder for Bangla-English hallucination detection. The benchmark
showed no single model wins both languages (BanglaBERT best on Bangla, the
English/multilingual encoders best on English), so instead of forcing one model to
cover both we *fuse two specialists*:

    claim ─┬─► BanglaBERT      (Bangla specialist)      ─► h_b ─► proj ─► z_b
           └─► XLM-R           (multilingual "general") ─► h_m ─► proj ─► z_m

    lang (from script) ─► lang-embed ─► le
    g      = σ(W[z_b ; z_m ; le])           # gate: content AND language aware
    fused  = g ⊙ z_b + (1-g) ⊙ z_m          # gate learns which encoder to trust
    logits = head([fused ; le])             # gate is load-bearing (no bypass)

Both encoders are fine-tuned, so the fusion combines *task-adapted* signals, not
frozen features. Language is detected from Unicode script (Bengali block vs Latin),
so the model is fully self-contained — it never reads the dataset's language field.

Design note (v2). The first version conditioned the gate on the language embedding
alone and *also* fed the head the raw z_b and z_m. With only two possible language
ids the gate could emit just two distinct vectors for the entire dataset, and the
bypass meant the head never needed it — so it collapsed to a 50/50 mix (measured:
bn=0.491, en=0.507, i.e. marginally *more* Bangla-encoder weight on English than on
Bangla) and the interpretability claim it was built for did not hold. Two changes
fix that: the gate now sees the encoded content, and `gated_bottleneck=True` removes
the bypass so the mixture is the only path to the classifier. The bypass variant is
kept (`gated_bottleneck=False`) and trained as an explicit ablation.

Same fit/predict contract as every other detector in the benchmark, so it drops
straight into main.py's comparison table and cross-lingual ablation.
"""
import os
import re
import sys

import numpy as np

if sys.platform == "win32":
    import site
    for _sp in site.getsitepackages():
        _tlib = os.path.join(_sp, "torch", "lib")
        if os.path.isdir(_tlib):
            os.add_dll_directory(_tlib)
            break

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score

from config import (
    FUSION_BANGLA_MODEL, FUSION_MULTI_MODEL, FUSION_PROJ_DIM, FUSION_LANG_DIM,
    FUSION_MAX_LEN, FUSION_BATCH_SIZE, FUSION_EPOCHS, FUSION_LR, FUSION_HEAD_LR,
    FUSION_GATED_BOTTLENECK, FUSION_DISPLAY_NAME,
    VAL_SIZE, RANDOM_SEED, EARLY_STOP_PATIENCE,
)

torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_USE_AMP = DEVICE.type == "cuda"

_BENGALI = re.compile(r"[ঀ-৿]")


def detect_lang_id(text: str) -> int:
    """1 = Bangla, 0 = English/other — decided from Unicode script, not the
    dataset. Bengali and Latin scripts are disjoint, so this is ~100% accurate
    and keeps the model self-contained."""
    t = str(text)
    bn = len(_BENGALI.findall(t))
    alpha = sum(ch.isalpha() for ch in t)
    return 1 if (alpha and bn / alpha > 0.5) else 0


def _load_tokenizer(name):
    try:
        return AutoTokenizer.from_pretrained(name, use_fast=False)
    except Exception:
        return AutoTokenizer.from_pretrained(name, use_fast=True)


class FusionDataset(Dataset):
    def __init__(self, texts, labels, tok_b, tok_m, max_len=FUSION_MAX_LEN):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tok_b, self.tok_m, self.max_len = tok_b, tok_m, max_len

    def __len__(self):
        return len(self.labels)

    def _enc(self, tok, text):
        return tok(text, max_length=self.max_len, padding="max_length",
                   truncation=True, return_tensors="pt")

    def __getitem__(self, i):
        t = self.texts[i]
        eb, em = self._enc(self.tok_b, t), self._enc(self.tok_m, t)
        item = {
            "b_ids": eb["input_ids"].squeeze(0),
            "b_mask": eb["attention_mask"].squeeze(0),
            "m_ids": em["input_ids"].squeeze(0),
            "m_mask": em["attention_mask"].squeeze(0),
            "lang": torch.tensor(detect_lang_id(t), dtype=torch.long),
            "label": torch.tensor(int(self.labels[i]), dtype=torch.long),
        }
        if "token_type_ids" in eb:                      # BanglaBERT (ELECTRA) uses them
            item["b_tt"] = eb["token_type_ids"].squeeze(0)
        return item


class FusionNet(nn.Module):
    def __init__(self, bangla_name, multi_name, proj_dim=FUSION_PROJ_DIM,
                 lang_dim=FUSION_LANG_DIM, n_lang=2, dropout=0.2,
                 gated_bottleneck=FUSION_GATED_BOTTLENECK):
        super().__init__()
        self.gated_bottleneck = gated_bottleneck
        self.bangla = AutoModel.from_pretrained(bangla_name)
        self.multi = AutoModel.from_pretrained(multi_name)
        db = self.bangla.config.hidden_size
        dm = self.multi.config.hidden_size
        self.proj_b = nn.Linear(db, proj_dim)
        self.proj_m = nn.Linear(dm, proj_dim)
        self.lang_emb = nn.Embedding(n_lang, lang_dim)
        # Gate sees the encoded claim as well as its language, so it mixes per
        # example. Conditioned on language alone it could only ever emit two
        # distinct vectors across the whole dataset.
        self.gate = nn.Linear(proj_dim * 2 + lang_dim, proj_dim)
        head_in = (proj_dim + lang_dim) if gated_bottleneck \
            else (proj_dim * 3 + lang_dim)      # gated;lang  vs  z_b;z_m;gated;lang
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, 2),
        )

    def encoder_parameters(self):
        """Pretrained weights — fine-tuned at the small encoder LR."""
        return list(self.bangla.parameters()) + list(self.multi.parameters())

    def head_parameters(self):
        """Randomly-initialised weights (projections, lang embedding, gate, head)
        — trained at the much larger head LR."""
        enc = {id(p) for p in self.encoder_parameters()}
        return [p for p in self.parameters() if id(p) not in enc]

    @staticmethod
    def _mean_pool(last_hidden, mask):
        m = mask.unsqueeze(-1).float()
        return (last_hidden * m).sum(1) / m.sum(1).clamp(min=1.0)

    def _encode(self, model, ids, mask, tt=None):
        kw = {"input_ids": ids, "attention_mask": mask}
        if tt is not None:
            kw["token_type_ids"] = tt
        return self._mean_pool(model(**kw).last_hidden_state, mask)

    def forward(self, batch, return_gate=False):
        hb = self._encode(self.bangla, batch["b_ids"], batch["b_mask"], batch.get("b_tt"))
        hm = self._encode(self.multi, batch["m_ids"], batch["m_mask"])
        z_b, z_m = self.proj_b(hb), self.proj_m(hm)
        le = self.lang_emb(batch["lang"])
        g = torch.sigmoid(self.gate(torch.cat([z_b, z_m, le], dim=-1)))
        gated = g * z_b + (1.0 - g) * z_m               # (0,1)^proj_dim per example
        feats = torch.cat([gated, le], dim=-1) if self.gated_bottleneck \
            else torch.cat([z_b, z_m, gated, le], dim=-1)
        logits = self.head(feats)
        return (logits, g) if return_gate else logits


class FusionWrapper:
    """Fine-tune the dual-encoder fusion detector. Same fit/predict contract as
    the other detectors so it slots into the benchmark unchanged."""

    def __init__(self, display_name=FUSION_DISPLAY_NAME,
                 gated_bottleneck=FUSION_GATED_BOTTLENECK):
        self.display_name = display_name
        self.gated_bottleneck = gated_bottleneck
        self.gate_stats = {}          # filled by predict(); reported in the paper
        self.tok_b = self.tok_m = self.model = None

    def release(self):
        """Free both encoders and the best-state clone from VRAM.

        The two fusion variants train back to back in one process, and each holds
        ~1.5 GB of weights plus an on-GPU checkpoint of the same size. Without an
        explicit release the second variant loads on top of the first and OOMs on a
        card that is already carrying two encoders."""
        self.model = self.tok_b = self.tok_m = None
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    def _move(self, batch):
        return {k: v.to(DEVICE) for k, v in batch.items()}

    def _val_mask(self, groups, n, rng):
        """Leakage-free (id-grouped) validation mask, mirroring the transformers."""
        if groups is not None:
            groups = np.asarray(groups)
            uniq = np.unique(groups)
            val_ids = set(rng.choice(uniq, size=max(1, int(len(uniq) * VAL_SIZE)),
                                     replace=False))
            return np.array([g in val_ids for g in groups])
        idx = rng.permutation(n)
        mask = np.zeros(n, dtype=bool)
        mask[idx[:max(1, int(n * VAL_SIZE))]] = True
        return mask

    def fit(self, X_train, y_train, groups=None):
        print(f"\nLoading {self.display_name}: {FUSION_BANGLA_MODEL} + {FUSION_MULTI_MODEL}",
              flush=True)
        print(f"[{self.display_name}] device: {DEVICE} | bf16 autocast: {_USE_AMP} | "
              f"gated_bottleneck: {self.gated_bottleneck}", flush=True)
        self.tok_b = _load_tokenizer(FUSION_BANGLA_MODEL)
        self.tok_m = _load_tokenizer(FUSION_MULTI_MODEL)
        self.model = FusionNet(FUSION_BANGLA_MODEL, FUSION_MULTI_MODEL,
                               gated_bottleneck=self.gated_bottleneck).to(DEVICE)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

        X_train = np.asarray(X_train, dtype=object)
        y_train = np.asarray(y_train, dtype=int)
        rng = np.random.default_rng(RANDOM_SEED)
        val_mask = self._val_mask(groups, len(X_train), rng)
        X_tr, y_tr = X_train[~val_mask], y_train[~val_mask]
        X_val, y_val = X_train[val_mask], y_train[val_mask]

        counts = np.bincount(y_tr, minlength=2).astype(np.float32)
        w = len(y_tr) / (2.0 * np.maximum(counts, 1.0))
        class_weights = torch.tensor(w, dtype=torch.float32, device=DEVICE)
        print(f"  class weights (0=hallu,1=correct): {w.round(3).tolist()}", flush=True)

        def loader(X, y, shuffle):
            ds = FusionDataset(X, y, self.tok_b, self.tok_m)
            return DataLoader(ds, batch_size=FUSION_BATCH_SIZE, shuffle=shuffle), ds

        tr_loader, tr_ds = loader(X_tr, y_tr, True)
        val_loader, _ = loader(X_val, y_val, False)

        # Discriminative learning rates. At the encoders' 2e-5 the freshly
        # initialised projections, gate and head barely move over a run this short.
        optimizer = AdamW(
            [{"params": self.model.encoder_parameters(), "lr": FUSION_LR},
             {"params": self.model.head_parameters(), "lr": FUSION_HEAD_LR}],
            lr=FUSION_LR, weight_decay=0.01)
        total_steps = len(tr_loader) * FUSION_EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(0.1 * total_steps), total_steps)

        best_f1, best_state, patience, bad = -1.0, None, EARLY_STOP_PATIENCE, 0
        for epoch in range(FUSION_EPOCHS):
            self.model.train()
            total_loss = 0.0
            for batch in tr_loader:
                batch = self._move(batch)
                labels = batch["label"]
                with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=_USE_AMP):
                    logits = self.model(batch)
                loss = F.cross_entropy(logits.float(), labels, weight=class_weights)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item() * len(labels)

            f1 = self._eval_f1(val_loader)
            print(f"  [{self.display_name}] Epoch {epoch+1}/{FUSION_EPOCHS} — "
                  f"train_loss={total_loss/len(tr_ds):.4f} | val_macroF1={f1:.4f}", flush=True)
            if f1 > best_f1:
                best_f1, bad = f1, 0
                # Checkpoint on-GPU. Cloning the ~1.5 GB state to CPU OOMs host RAM
                # under WSL2 (XLM-R's 250k-token embedding is a single 768 MB alloc);
                # GPU RAM is plentiful here, so keep the best weights on-device.
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    print(f"  [{self.display_name}] Early stopping at epoch {epoch+1} "
                          f"(best val_macroF1={best_f1:.4f}).", flush=True)
                    break
        else:
            print(f"  [{self.display_name}] NOTE: hit the {FUSION_EPOCHS}-epoch cap "
                  f"without early stopping — it may still be improving.", flush=True)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def _eval_f1(self, loader):
        self.model.eval()
        preds, gold = [], []
        with torch.no_grad():
            for batch in loader:
                gold.extend(batch["label"].numpy())
                batch = self._move(batch)
                with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=_USE_AMP):
                    logits = self.model(batch)
                preds.extend(logits.argmax(1).cpu().numpy())
        return f1_score(gold, preds, average="macro", zero_division=0)

    def predict(self, X):
        y_dummy = np.zeros(len(X), dtype=int)
        ds = FusionDataset(X, y_dummy, self.tok_b, self.tok_m)
        loader = DataLoader(ds, batch_size=FUSION_BATCH_SIZE)
        self.model.eval()
        preds = []
        # Empirical gate, measured on the real evaluation data rather than read off
        # the weights: mean over the gate's proj_dim, averaged per language. 1.0 =
        # all weight on the Bangla encoder, 0.0 = all weight on XLM-R.
        gsum = np.zeros(2, dtype=np.float64)      # index = lang id (0=en, 1=bn)
        gcnt = np.zeros(2, dtype=np.int64)
        with torch.no_grad():
            for batch in loader:
                batch = self._move(batch)
                with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=_USE_AMP):
                    logits, g = self.model(batch, return_gate=True)
                preds.extend(logits.argmax(1).cpu().numpy())
                gm = g.float().mean(dim=-1).cpu().numpy()
                lang = batch["lang"].cpu().numpy()
                for lid in (0, 1):
                    m = lang == lid
                    if m.any():
                        gsum[lid] += float(gm[m].sum())
                        gcnt[lid] += int(m.sum())

        self.gate_stats = {
            "bn": float(gsum[1] / gcnt[1]) if gcnt[1] else float("nan"),
            "en": float(gsum[0] / gcnt[0]) if gcnt[0] else float("nan"),
            "n_bn": int(gcnt[1]), "n_en": int(gcnt[0]),
        }
        print(f"  [{self.display_name}] empirical gate (weight on the Bangla encoder) "
              f"— bn={self.gate_stats['bn']:.3f} en={self.gate_stats['en']:.3f} "
              f"[n_bn={gcnt[1]}, n_en={gcnt[0]}]", flush=True)
        return np.array(preds)


def train_fusion(X_train, y_train, groups=None,
                 display_name=FUSION_DISPLAY_NAME,
                 gated_bottleneck=FUSION_GATED_BOTTLENECK):
    return FusionWrapper(display_name=display_name,
                         gated_bottleneck=gated_bottleneck).fit(
        X_train, y_train, groups=groups)
