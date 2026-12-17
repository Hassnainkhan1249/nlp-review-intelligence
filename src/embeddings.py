"""Pre-trained GloVe word vectors (Pennington, Socher & Manning, 2014).

GloVe 6B-300d (Wikipedia 2014 + Gigaword 5; 400k lower-cased words) is loaded
from the Hugging Face hub mirror published by sentence-transformers, which
stores the matrix as a PyTorch tensor and the vocabulary as a JSON list, so no
extra library (e.g. gensim) is needed.  The vectors are used

* to initialise the LSTM embedding layer, and
* to build the embedding (dense) retriever for RAG,

and they are never updated on validation/test data.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import config as C

_ST_VOCAB = "0_WordEmbeddings/whitespacetokenizer_config.json"
_ST_WEIGHTS = "0_WordEmbeddings/pytorch_model.bin"


def _glove_files() -> tuple[Path, Path]:
    """Return local paths of (vocab json, weight tensor).

    If the environment variable CCP_GLOVE_DIR points at a folder holding the two
    files (same layout as the hub repo), it is used; otherwise the files are
    downloaded from the hub (and cached by huggingface_hub).
    """
    local = os.environ.get("CCP_GLOVE_DIR")
    if local:
        return Path(local) / _ST_VOCAB, Path(local) / _ST_WEIGHTS
    from huggingface_hub import hf_hub_download
    rev = C.HF_REVISIONS.get(C.GLOVE_REPO)
    v = hf_hub_download(C.GLOVE_REPO, _ST_VOCAB, revision=rev)
    w = hf_hub_download(C.GLOVE_REPO, _ST_WEIGHTS, revision=rev)
    return Path(v), Path(w)


class GloVe:
    """Small wrapper: word -> vector, nearest neighbours by cosine similarity."""

    def __init__(self, words: list[str], vectors: np.ndarray, top_n: int):
        self.words = words
        self.index = {w: i for i, w in enumerate(words)}
        self.vectors = vectors.astype(np.float32)
        self.dim = vectors.shape[1]
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.unit = self.vectors / np.maximum(norms, 1e-8)
        self.top_n = top_n   # neighbour search restricted to the top_n frequent words

    def __contains__(self, w):
        return w in self.index

    def __getitem__(self, w):
        return self.vectors[self.index[w]]

    def nearest(self, word: str, k: int = 8) -> list[tuple[str, float]]:
        if word not in self.index:
            return []
        sims = self.unit[: self.top_n] @ self.unit[self.index[word]]
        order = np.argsort(-sims)
        out = [(self.words[i], float(sims[i])) for i in order[: k + 1] if self.words[i] != word]
        return out[:k]


def load_glove(needed: set[str] | None = None, top_n: int = C.GLOVE_TOP_N) -> GloVe:
    """Load GloVe and keep the `top_n` most frequent words plus every word in
    `needed` (the corpus vocabulary), which keeps memory small."""
    import torch
    vocab_path, weight_path = _glove_files()
    vocab = json.loads(Path(vocab_path).read_text())["vocab"]
    state = torch.load(weight_path, map_location="cpu", weights_only=True)
    mat = next(iter(state.values())).numpy()       # tensor "emb_layer.weight", one row per vocab entry
    assert mat.shape[0] == len(vocab), (mat.shape, len(vocab))
    n = min(len(vocab), C.GLOVE_MAX_WORDS + 1)     # GloVe is frequency-ordered; keep the 200k most frequent
    vocab, mat = vocab[:n], mat[:n]
    # row 0 is the all-zero "PADDING_TOKEN" added by sentence-transformers -> skip it
    keep = list(range(1, min(top_n + 1, len(vocab))))
    if needed:
        seen = set(keep)
        keep += [i for i, w in enumerate(vocab) if i not in seen and w in needed]
    words = [vocab[i] for i in keep]
    return GloVe(words, mat[keep], top_n=min(top_n, len(keep)))


def embedding_matrix(glove: GloVe, itos: list[str], seed: int) -> tuple[np.ndarray, float]:
    """Build an embedding matrix for a model vocabulary.  Words missing from
    GloVe get small random vectors; index 0 (<pad>) is all zeros.
    Returns the matrix and the GloVe coverage of the vocabulary."""
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 0.1, size=(len(itos), glove.dim)).astype(np.float32)
    hit = 0
    for i, w in enumerate(itos):
        key = w[4:] if w.startswith("NEG_") else w
        if key in glove:
            m[i] = glove[key]
            hit += 1
    m[0] = 0.0
    return m, hit / max(1, len(itos) - 2)
