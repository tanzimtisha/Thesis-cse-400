"""Poly-FEVER bn+en data layer.

Responsibilities (single purpose: turn the raw Poly-FEVER TSV into clean,
leakage-free train/test tensors of (claim text, binary label)):

  raw TSV  ->  clean long frame [id, language, text, label]  ->  id-level
  leakage-free split  ->  (X, y) arrays + per-language ablation splits.

Design notes
------------
* Each Poly-FEVER row is ONE claim rendered in all 11 languages (dense/parallel),
  with a single shared `ID` and `Label`. We melt the bn/en columns into long
  format, so each claim yields (at most) one en example and one bn example that
  SHARE an id.
* Leakage-free split is done on `id` (stratified by label) so a claim's en and
  bn versions never straddle train and test — the "no claim shared between
  train and test" protocol the brief requires, made airtight for parallel data.
* We do NOT use datasets.load_dataset(): it parses this 245 MB TSV through its
  CSV backend and runs out of memory on malformed/unterminated-quote lines.
  Reading the raw TSV with QUOTE_NONE + on_bad_lines="skip" deterministically
  keeps the well-formed 14-column rows (~99.5%) and drops the rest.
"""
import os
import re
import csv

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

from config import (
    HF_DATASET, HF_FILENAME, LANGUAGES, LABEL_MAP, MAX_CLAIMS,
    TEST_SIZE, RANDOM_SEED, CACHE_PARQUET,
)

EXPECTED_COLS = [
    "ID", "Label", "Topic Distribution",
    "en", "zh-CN", "hi", "ar", "bn", "ja", "ko", "ta", "th", "ka", "am",
]

_WS = re.compile(r"\s+")


def clean_text(s: str) -> str:
    """Normalise a claim: strip a single wrapping pair of double quotes and
    un-double internal quotes (both artefacts of the CSV->TSV conversion),
    then collapse whitespace."""
    s = str(s).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    s = s.replace('""', '"')
    return _WS.sub(" ", s).strip()


def _read_raw_tsv() -> pd.DataFrame:
    path = hf_hub_download(HF_DATASET, HF_FILENAME, repo_type="dataset")
    df = pd.read_csv(
        path, sep="\t", dtype=str, keep_default_na=False,
        quoting=csv.QUOTE_NONE, engine="c", on_bad_lines="skip",
    )
    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Poly-FEVER schema mismatch — missing {missing}; got {list(df.columns)}"
        )
    return df


def build_long(force_rebuild: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Return the full cleaned long-format frame [id, language, text, label] for
    the configured LANGUAGES. Cached to parquet; the cache is cap-independent
    (MAX_CLAIMS is applied downstream), so changing the cap needs no rebuild."""
    if os.path.exists(CACHE_PARQUET) and not force_rebuild:
        long = pd.read_parquet(CACHE_PARQUET)
        if verbose:
            print(f"[data] loaded cached long frame: {len(long):,} rows "
                  f"({CACHE_PARQUET})")
        return long

    if verbose:
        print("[data] building long frame from raw Poly-FEVER TSV ...")
    wide = _read_raw_tsv()
    n_raw = len(wide)

    wide["lab"] = wide["Label"].str.strip().str.lower().map(LABEL_MAP)
    wide = wide[wide["lab"].notna()].copy()
    wide["lab"] = wide["lab"].astype(int)
    wide["ID"] = wide["ID"].str.strip()

    frames = []
    for lang in LANGUAGES:
        if lang not in wide.columns:
            raise ValueError(f"Language column '{lang}' not present in dataset")
        sub = pd.DataFrame({
            "id": wide["ID"].to_numpy(),
            "language": lang,
            "text": [clean_text(t) for t in wide[lang].to_numpy()],
            "label": wide["lab"].to_numpy(),
        })
        sub = sub[sub["text"].str.len() > 0]
        frames.append(sub)

    long = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(CACHE_PARQUET), exist_ok=True)
    long.to_parquet(CACHE_PARQUET, index=False)
    if verbose:
        print(f"[data] parsed {n_raw:,} well-formed rows -> {len(long):,} "
              f"bn+en examples ({long['id'].nunique():,} claims). "
              f"Cached to {CACHE_PARQUET}")
    return long


def apply_cap(long: pd.DataFrame, max_claims=MAX_CLAIMS) -> pd.DataFrame:
    """Optionally keep only `max_claims` unique claims (deterministic sample) —
    for fast development runs. Both language versions of a kept claim survive."""
    if not max_claims:
        return long
    rng = np.random.default_rng(RANDOM_SEED)
    ids = long["id"].unique()
    keep = set(rng.choice(ids, size=min(max_claims, len(ids)), replace=False))
    return long[long["id"].isin(keep)].reset_index(drop=True)


def leakage_free_split(long: pd.DataFrame, test_size=TEST_SIZE, seed=RANDOM_SEED):
    """Split on claim id (stratified by label) so a claim's en & bn versions
    never straddle train/test. Returns (train_df, test_df)."""
    claims = long.drop_duplicates("id")[["id", "label"]]
    tr_ids, te_ids = train_test_split(
        claims["id"], test_size=test_size, random_state=seed,
        stratify=claims["label"],
    )
    tr_ids, te_ids = set(tr_ids), set(te_ids)
    train = long[long["id"].isin(tr_ids)].reset_index(drop=True)
    test = long[long["id"].isin(te_ids)].reset_index(drop=True)
    assert not (set(train["id"]) & set(test["id"])), "LEAKAGE: id overlap!"
    return train, test


def xy(df: pd.DataFrame):
    """(text array, label array) for a (sub)frame — the model .fit/.predict input."""
    return df["text"].to_numpy(), df["label"].to_numpy().astype(int)


def language_test_splits(test_df: pd.DataFrame):
    """Per-language held-out TEST sets for the English-vs-Bangla ablation.
    Returns {lang: (X_test, y_test)}."""
    out = {}
    for lang in LANGUAGES:
        d = test_df[test_df["language"] == lang]
        if len(d) >= 10:
            out[lang] = xy(d)
    return out


def _label_dist(df: pd.DataFrame) -> dict:
    return df["label"].value_counts().reindex([0, 1], fill_value=0).to_dict()


def summarize(long: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame):
    print("\n--- Poly-FEVER bn+en split summary ---")
    print(f"Examples: {len(long):,} | unique claims: {long['id'].nunique():,}")
    print(f"Per-language rows: {long['language'].value_counts().to_dict()}")
    print(f"Overall label (0=hallucinated, 1=correct): {_label_dist(long)}")
    print(f"Train: {len(train):,} rows / {train['id'].nunique():,} claims "
          f"-> label {_label_dist(train)}")
    print(f"Test : {len(test):,} rows / {test['id'].nunique():,} claims "
          f"-> label {_label_dist(test)}")
    for lang in LANGUAGES:
        d = test[test["language"] == lang]
        print(f"  test[{lang}]: {len(d):,} rows -> label {_label_dist(d)}")
    print("---------------------------------------\n")


def load_splits(max_claims=MAX_CLAIMS, force_rebuild: bool = False, verbose: bool = True):
    """Convenience: full path from raw data to (train_df, test_df)."""
    long = apply_cap(build_long(force_rebuild=force_rebuild, verbose=verbose), max_claims)
    train, test = leakage_free_split(long)
    if verbose:
        summarize(long, train, test)
    return train, test
