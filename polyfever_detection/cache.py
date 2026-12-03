"""Predictions cache — the resume primitive for the benchmark run.

Training is the only expensive step in the pipeline. Once a model's predictions
on the *full, ordered* test set are cached, every downstream artefact (metrics,
confusion matrix, comparison bar/radar, language + length ablations) can be
rebuilt from those predictions alone, without the model object. So an
interrupted run resumes by skipping the models it already finished instead of
redoing hours of GPU work.

Each cache file also stores a fingerprint of the test set (its ordered claim
ids). A cached prediction is only reused when the fingerprint matches the
current split, so changing the dataset or the --max-claims cap safely
invalidates stale caches rather than silently misaligning predictions.
"""
import os
import hashlib

import numpy as np

from config import PREDS_DIR


def fingerprint(test_df) -> str:
    """Stable identity of a test set: row count + md5 of its ordered claim ids.
    Two runs share a fingerprint iff their test rows are the same claims in the
    same order — exactly the condition under which cached predictions align."""
    ids = "".join(test_df["id"].astype(str).tolist())
    digest = hashlib.md5(ids.encode("utf-8")).hexdigest()[:12]
    return f"{len(test_df)}_{digest}"


def _path(name: str) -> str:
    safe = name.replace(" ", "_").replace("/", "_")
    return os.path.join(PREDS_DIR, f"{safe}.npz")


def has(name: str, fp: str) -> bool:
    """True iff a cached prediction for `name` exists and matches fingerprint `fp`."""
    path = _path(name)
    if not os.path.exists(path):
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            return str(d["fp"]) == fp
    except Exception:
        return False


def load(name: str, fp: str) -> np.ndarray:
    with np.load(_path(name), allow_pickle=False) as d:
        if str(d["fp"]) != fp:
            raise ValueError(f"cache fingerprint mismatch for {name!r}")
        return d["preds"].astype(int)


def save(name: str, preds, fp: str) -> None:
    preds = np.asarray(preds).astype(np.int64)
    np.savez(_path(name), preds=preds, fp=np.array(fp))
