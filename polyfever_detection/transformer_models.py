"""Transformer detectors (the pretrained-encoder family): RoBERTa, DeBERTa,
BanglaBERT, fine-tuned for binary claim classification.

Key adaptations for Poly-FEVER:
* single-claim input (no prompt/answer pair) — the "identical input" all models
  share;
* a leakage-free validation split: whole claim ids are held out for early
  stopping, so a claim's en and bn versions never straddle train/val either;
* class-weighted loss + early stopping on macro-F1 — Poly-FEVER is 60/40, and a
  transformer left to minimise plain accuracy simply predicts the majority
  ("always correct"); weighting the loss and selecting on macro-F1 makes it
  learn to actually flag hallucinated claims;
* bf16 autocast on CUDA — faster on Ampere+/Blackwell and avoids the fp16
  underflow that made DeBERTa-v3 diverge to NaN.
"""
import os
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
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import f1_score

from config import (
    TRANSFORMER_MAX_LEN, TRANSFORMER_BATCH_SIZE, TRANSFORMER_EPOCHS,
    TRANSFORMER_LR, TRANSFORMER_MODELS, TRANSFORMER_MODEL_CONFIG,
    VAL_SIZE, RANDOM_SEED, EARLY_STOP_PATIENCE,
)

torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_USE_AMP = DEVICE.type == "cuda"
print(f"[Transformer] device: {DEVICE} | bf16 autocast: {_USE_AMP}")


class ClaimDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=TRANSFORMER_MAX_LEN):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tok(
            self.texts[idx], max_length=self.max_len,
            padding="max_length", truncation=True, return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"].squeeze(0)
        return item


class TransformerWrapper:
    """Fine-tune a HuggingFace encoder for binary hallucination classification."""

    def __init__(self, model_name, display_name):
        self.model_name = model_name
        self.display_name = display_name
        self.tokenizer = None
        self.model = None
        self.class_weights = None

    def _load(self):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=False)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2).to(DEVICE)

    def _logits(self, batch):
        kw = {
            "input_ids": batch["input_ids"].to(DEVICE),
            "attention_mask": batch["attention_mask"].to(DEVICE),
        }
        if "token_type_ids" in batch:
            kw["token_type_ids"] = batch["token_type_ids"].to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, dtype=torch.bfloat16, enabled=_USE_AMP):
            return self.model(**kw).logits

    def _val_mask(self, n, groups, rng):
        """Leakage-free (group-aware) validation mask over training rows."""
        if groups is not None:
            groups = np.asarray(groups)
            uniq = np.unique(groups)
            n_val = max(1, int(len(uniq) * VAL_SIZE))
            val_ids = set(rng.choice(uniq, size=n_val, replace=False))
            return np.array([g in val_ids for g in groups])
        idx = rng.permutation(n)
        n_val = max(1, int(n * VAL_SIZE))
        mask = np.zeros(n, dtype=bool)
        mask[idx[:n_val]] = True
        return mask

    def fit(self, X_train, y_train, groups=None):
        lr, eps, warmup_ratio = TRANSFORMER_MODEL_CONFIG.get(
            self.display_name, (TRANSFORMER_LR, 1e-8, 0.10))
        print(f"\nLoading {self.model_name}  (lr={lr}, eps={eps})")
        self._load()

        X_train = np.asarray(X_train, dtype=object)
        y_train = np.asarray(y_train, dtype=int)
        rng = np.random.default_rng(RANDOM_SEED)

        val_mask = self._val_mask(len(X_train), groups, rng)
        tr_mask = ~val_mask
        X_tr, y_tr = X_train[tr_mask], y_train[tr_mask]
        X_val, y_val = X_train[val_mask], y_train[val_mask]

        # inverse-frequency class weights (counter the 60/40 majority bias)
        counts = np.bincount(y_tr, minlength=2).astype(np.float32)
        w = len(y_tr) / (2.0 * np.maximum(counts, 1.0))
        self.class_weights = torch.tensor(w, dtype=torch.float32, device=DEVICE)
        print(f"  class weights (0=hallu,1=correct): {w.round(3).tolist()}")

        def make_loader(X, y, shuffle):
            ds = ClaimDataset(X, y, self.tokenizer)
            return DataLoader(ds, batch_size=TRANSFORMER_BATCH_SIZE, shuffle=shuffle), ds

        tr_loader, tr_ds = make_loader(X_tr, y_tr, True)
        val_loader, val_ds = make_loader(X_val, y_val, False)

        optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=0.01, eps=eps)
        total_steps = len(tr_loader) * TRANSFORMER_EPOCHS
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(warmup_ratio * total_steps), total_steps)

        best_val_f1, best_state, patience, bad = -1.0, None, EARLY_STOP_PATIENCE, 0

        for epoch in range(TRANSFORMER_EPOCHS):
            self.model.train()
            total_loss, nan_hit = 0.0, False
            for batch in tr_loader:
                labels = batch["label"].to(DEVICE)
                logits = self._logits(batch)
                # weighted loss in fp32 for stability under bf16 autocast
                loss = F.cross_entropy(logits.float(), labels, weight=self.class_weights)
                if torch.isnan(loss):
                    print(f"  [{self.display_name}] NaN loss at epoch {epoch+1}. Stopping.", flush=True)
                    nan_hit = True
                    break
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                total_loss += loss.item() * len(labels)
            if nan_hit:
                break

            # ── validate: select on macro-F1, NOT accuracy (collapse-proof) ──
            self.model.eval()
            preds, gold = [], []
            with torch.no_grad():
                for batch in val_loader:
                    preds.extend(self._logits(batch).argmax(1).cpu().numpy())
                    gold.extend(batch["label"].numpy())
            val_f1 = f1_score(gold, preds, average="macro", zero_division=0)
            val_acc = float(np.mean(np.array(preds) == np.array(gold)))
            print(f"  [{self.display_name}] Epoch {epoch+1}/{TRANSFORMER_EPOCHS} — "
                  f"train_loss={total_loss/len(tr_ds):.4f} | "
                  f"val_macroF1={val_f1:.4f} val_acc={val_acc:.4f}", flush=True)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    print(f"  [{self.display_name}] Early stopping at epoch {epoch+1} "
                          f"(best val_macroF1={best_val_f1:.4f}).", flush=True)
                    break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        return self

    def predict(self, X):
        ds = ClaimDataset(X, np.zeros(len(X), dtype=int), self.tokenizer)
        loader = DataLoader(ds, batch_size=TRANSFORMER_BATCH_SIZE)
        self.model.eval()
        preds = []
        with torch.no_grad():
            for batch in loader:
                preds.extend(self._logits(batch).argmax(1).cpu().numpy())
        return np.array(preds)


def train_transformers(X_train, y_train, model_keys=None, groups=None):
    if model_keys is None:
        model_keys = list(TRANSFORMER_MODELS.keys())
    trained = {}
    for name in model_keys:
        wrapper = TransformerWrapper(TRANSFORMER_MODELS[name], name)
        try:
            wrapper.fit(X_train, y_train, groups=groups)
            trained[name] = wrapper
        except Exception as e:
            print(f"  [WARNING] Failed to train {name}: {e}")
    return trained
