"""Dataset loading, de-duplication, reproducible sampling and stratified splits.

Corpus: Amazon Review Polarity (Zhang, Zhao & LeCun 2015, built from the SNAP
Amazon reviews of McAuley & Leskovec 2013).  1-2 star reviews are labelled
negative and 4-5 star reviews positive; 3-star (neutral) reviews were removed
by the dataset authors.  We draw a reproducible subset from the original
*test* split only, so the download stays small (~70 MB).
"""
from __future__ import annotations

import hashlib
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def _norm_for_dedup(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def load_raw() -> tuple[pd.DataFrame, dict]:
    """Download the original Amazon Polarity test split from Hugging Face.

    Returns the dataframe and a provenance dictionary (repo, file, commit).
    A local parquet copy is cached in data/ so later runs work offline.
    """
    local = C.DATA_DIR / "amazon_polarity_test.parquet"
    prov = {"repo": C.DATASET_REPO, "file": C.DATASET_FILE}
    if not local.exists():
        from huggingface_hub import hf_hub_download, HfApi
        path = hf_hub_download(C.DATASET_REPO, C.DATASET_FILE, repo_type="dataset",
                               revision=C.DATASET_REVISION)
        pd.read_parquet(path).to_parquet(local)
        try:
            info = HfApi().dataset_info(C.DATASET_REPO, revision=C.DATASET_REVISION)
            (C.DATA_DIR / "dataset_commit.txt").write_text(info.sha)
        except Exception:  # offline / rate-limited: provenance still has repo+file
            pass
    commit_file = C.DATA_DIR / "dataset_commit.txt"
    prov["commit"] = commit_file.read_text().strip() if commit_file.exists() else "unknown"
    df = pd.read_parquet(local)
    df = df.reset_index().rename(columns={"index": "source_row"})
    return df, prov


def build_corpus(df: pd.DataFrame, n: int = C.N_SAMPLE, seed: int = C.SEED) -> tuple[pd.DataFrame, dict]:
    """Combine title+content, remove duplicates, draw a stratified sample.

    De-duplication happens on the *full* source split before sampling and
    before splitting, so no duplicate can straddle train and test.
    """
    df = df.copy()
    df["title"] = df["title"].fillna("").str.strip()
    df["content"] = df["content"].fillna("").str.strip()
    df["text"] = (df["title"] + ". " + df["content"]).str.strip(". ").str.strip()
    stats = {"source_rows": len(df)}
    df["_key"] = df["text"].map(_norm_for_dedup)
    df = df[df["_key"].str.len() > 0]
    df = df.drop_duplicates("_key", keep="first")
    stats["after_dedup"] = len(df)
    stats["duplicates_removed"] = stats["source_rows"] - stats["after_dedup"]
    # stratified sample of n reviews (balanced exactly as in the source)
    sample, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    sample = sample.sort_values("source_row").reset_index(drop=True)
    sample["review_id"] = sample["source_row"].map(lambda i: f"amzpol_test_{i:06d}")
    sample["label_name"] = sample["label"].map(C.LABEL_NAMES)
    stats["sample_size"] = len(sample)
    return sample[["review_id", "source_row", "title", "content", "text", "label", "label_name"]], stats


def stratified_split(corpus: pd.DataFrame, seed: int = C.SEED) -> pd.DataFrame:
    """Stratified 80:10:10 train/validation/test split with seed 42."""
    tr, rest = train_test_split(corpus, test_size=0.2, stratify=corpus["label"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    out = corpus.copy()
    out["split"] = "train"
    out.loc[va.index, "split"] = "validation"
    out.loc[te.index, "split"] = "test"
    return out


def check_splits(corpus: pd.DataFrame) -> pd.DataFrame:
    """Assert no ID or text overlap between splits; return class-count table."""
    ids = {s: set(corpus.loc[corpus.split == s, "review_id"]) for s in ("train", "validation", "test")}
    assert not (ids["train"] & ids["validation"]) and not (ids["train"] & ids["test"]) \
        and not (ids["validation"] & ids["test"]), "ID overlap between splits"
    keys = corpus["text"].map(_norm_for_dedup)
    assert keys.is_unique, "duplicate texts in corpus"
    table = pd.crosstab(corpus["split"], corpus["label_name"], margins=True, margins_name="total")
    return table.reindex(["train", "validation", "test", "total"])


def fingerprint(corpus: pd.DataFrame) -> str:
    """Short hash of (id, split, label) so a re-run can prove identical splits."""
    s = "|".join(corpus.sort_values("review_id")[["review_id", "split", "label"]].astype(str).agg(",".join, axis=1))
    return hashlib.sha256(s.encode()).hexdigest()[:16]
