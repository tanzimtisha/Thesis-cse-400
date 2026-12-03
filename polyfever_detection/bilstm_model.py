"""BiLSTM detector (the recurrent family).

Reads raw claim strings, builds its own word vocabulary (Python's \\w unicode
tokeniser covers Bangla script), and trains a 2-layer bidirectional LSTM. Same
fit/predict contract as the other detectors."""
import os
import sys
import re
from collections import Counter

import numpy as np

from sklearn.metrics import f1_score

from config import (
    BILSTM_VOCAB_SIZE, BILSTM_EMBED_DIM, BILSTM_HIDDEN_DIM,
    BILSTM_DROPOUT, BILSTM_EPOCHS, BILSTM_BATCH_SIZE, BILSTM_LR,
    MAX_TEXT_LEN, RANDOM_SEED, VAL_SIZE, EARLY_STOP_PATIENCE,
)


def _get_torch():
    if sys.platform == "win32":
        import site
        for sp in site.getsitepackages():
            tlib = os.path.join(sp, "torch", "lib")
            if os.path.isdir(tlib):
                os.add_dll_directory(tlib)
                break
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    return torch, nn, DataLoader


def simple_tokenize(text):
    # \w is Unicode-aware in Python 3 -> matches Bangla letters as word chars.
    return re.findall(r"\w+", str(text).lower())


class Vocabulary:
    PAD, UNK = 0, 1

    def __init__(self, max_size=BILSTM_VOCAB_SIZE):
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.max_size = max_size

    def build(self, texts):
        counter = Counter()
        for t in texts:
            counter.update(simple_tokenize(t))
        for word, _ in counter.most_common(self.max_size - 2):
            self.word2idx[word] = len(self.word2idx)

    def encode(self, text, max_len=MAX_TEXT_LEN):
        tokens = simple_tokenize(text)[:max_len]
        ids = [self.word2idx.get(t, self.UNK) for t in tokens]
        ids += [self.PAD] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.word2idx)


class BiLSTMWrapper:
    """Sklearn-compatible wrapper around a BiLSTM classifier."""

    def __init__(self):
        self.vocab = None
        self.model = None
        self._torch = None
        self._device = None

    def _build_classes(self):
        torch, nn, _ = _get_torch()

        class _TextDataset:
            def __init__(self, data, labels):
                self.data = data
                self.labels = labels

            def __len__(self):
                return len(self.labels)

            def __getitem__(self, idx):
                return (
                    torch.tensor(self.data[idx], dtype=torch.long),
                    torch.tensor(self.labels[idx], dtype=torch.long),
                )

        class _BiLSTM(nn.Module):
            def __init__(self, vocab_size, embed_dim, hidden_dim,
                         num_classes=2, dropout=BILSTM_DROPOUT):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm = nn.LSTM(
                    embed_dim, hidden_dim, num_layers=2,
                    bidirectional=True, batch_first=True, dropout=dropout,
                )
                self.dropout = nn.Dropout(dropout)
                self.fc = nn.Linear(hidden_dim * 2, num_classes)

            def forward(self, x):
                emb = self.dropout(self.embedding(x))
                _, (hn, _) = self.lstm(emb)
                hidden = torch.cat([hn[-2], hn[-1]], dim=1)
                return self.fc(self.dropout(hidden))

        self._DatasetCls = _TextDataset
        self._ModelCls = _BiLSTM

    @staticmethod
    def _val_mask(groups, n, rng):
        """Leakage-free (id-grouped) validation mask, mirroring the transformers:
        a claim's en and bn rows always land on the same side of the split."""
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
        torch, nn, DataLoader = _get_torch()
        self._torch = torch
        self._build_classes()

        X_train = np.asarray(X_train, dtype=object)
        y_train = np.asarray(y_train, dtype=int)
        rng = np.random.default_rng(RANDOM_SEED)
        val_mask = self._val_mask(groups, len(X_train), rng)
        X_tr, y_tr = X_train[~val_mask], y_train[~val_mask]
        X_val, y_val = X_train[val_mask], y_train[val_mask]

        # Vocabulary is built on the training portion ONLY. Building it over the
        # validation rows too would let held-out text influence the model's input
        # representation, which is exactly the leak the id-grouped split prevents.
        self.vocab = Vocabulary()
        self.vocab.build(X_tr)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._device = device

        def loader(X, y, shuffle):
            ds = self._DatasetCls([self.vocab.encode(t) for t in X],
                                  list(np.asarray(y, dtype=int)))
            return DataLoader(ds, batch_size=BILSTM_BATCH_SIZE, shuffle=shuffle), ds

        tr_loader, tr_ds = loader(X_tr, y_tr, True)
        val_loader, _ = loader(X_val, y_val, False)

        self.model = self._ModelCls(
            len(self.vocab), BILSTM_EMBED_DIM, BILSTM_HIDDEN_DIM).to(device)

        # balance the 60/40 class ratio in the loss as well
        w = np.array([
            len(y_tr) / (2 * max(1, (y_tr == 0).sum())),
            len(y_tr) / (2 * max(1, (y_tr == 1).sum())),
        ], dtype=np.float32)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, device=device))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=BILSTM_LR)

        # Select on validation macro-F1, like every other neural model here. The
        # v1 BiLSTM had no validation set at all — it simply ran to the epoch cap
        # and kept the last weights, so a raised cap would only have bought it
        # more overfitting.
        best_f1, best_state, bad = -1.0, None, 0
        for epoch in range(BILSTM_EPOCHS):
            self.model.train()
            total_loss, correct = 0.0, 0
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(yb)
                correct += (logits.argmax(1) == yb).sum().item()

            self.model.eval()
            vp, vg = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    vp.extend(self.model(xb.to(device)).argmax(1).cpu().numpy())
                    vg.extend(yb.numpy())
            val_f1 = f1_score(vg, vp, average="macro", zero_division=0)
            print(f"  [BiLSTM] Epoch {epoch+1}/{BILSTM_EPOCHS} — "
                  f"train_loss={total_loss/len(tr_ds):.4f} "
                  f"train_acc={correct/len(tr_ds):.4f} | val_macroF1={val_f1:.4f}",
                  flush=True)

            if val_f1 > best_f1:
                best_f1, bad = val_f1, 0
                best_state = {k: v.cpu().clone()
                              for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= EARLY_STOP_PATIENCE:
                    print(f"  [BiLSTM] Early stopping at epoch {epoch+1} "
                          f"(best val_macroF1={best_f1:.4f}).", flush=True)
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict(self, X):
        torch = self._torch
        _, _, DataLoader = _get_torch()
        encoded = [self.vocab.encode(t) for t in X]
        ds = self._DatasetCls(encoded, np.zeros(len(X), dtype=int))
        loader = DataLoader(ds, batch_size=BILSTM_BATCH_SIZE)

        self.model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in loader:
                logits = self.model(xb.to(self._device))
                preds.extend(logits.argmax(1).cpu().numpy())
        return np.array(preds)


def train_bilstm(X_train, y_train, groups=None):
    print("Training BiLSTM...")
    model = BiLSTMWrapper()
    model.fit(X_train, y_train, groups=groups)
    print("  Done.")
    return model
