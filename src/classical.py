"""Bag-of-words / TF-IDF representations and Multinomial Naive Bayes.

The vectorisers receive *already preprocessed* token lists (identity analyzer)
so that the preprocessing ablation changes exactly one thing at a time.
Vocabulary and IDF weights are fitted on the training split only.
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def _identity(x):
    return x


def make_nb(rep: str = "tfidf", ngram=(1, 2), min_df=2, alpha=0.5, sublinear_tf=True) -> Pipeline:
    common = dict(analyzer=_identity, ngram_range=(1, 1), min_df=min_df, lowercase=False)
    if ngram != (1, 1):
        # identity analyzer cannot build n-grams itself -> use a callable that does
        common["analyzer"] = _NgramAnalyzer(ngram)
    vec = TfidfVectorizer(sublinear_tf=sublinear_tf, **common) if rep == "tfidf" else CountVectorizer(**common)
    return Pipeline([("vec", vec), ("nb", MultinomialNB(alpha=alpha))])


class _NgramAnalyzer:
    """Picklable analyzer that turns a token list into word n-grams."""

    def __init__(self, ngram):
        self.lo, self.hi = ngram

    def __call__(self, toks):
        out = []
        for n in range(self.lo, self.hi + 1):
            out.extend(" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1))
        return out


def tune_nb(X_tr, y_tr, X_va, y_va, rep="tfidf", grid=None):
    """Grid search on the validation split (never the test split)."""
    grid = grid or dict(ngram=[(1, 1), (1, 2)], min_df=[1, 2], alpha=[0.1, 0.3, 0.5, 1.0])
    rows, best, best_cfg = [], -1, None
    keys = list(grid)
    for combo in itertools.product(*[grid[k] for k in keys]):
        cfg = dict(zip(keys, combo))
        m = make_nb(rep=rep, **cfg).fit(X_tr, y_tr)
        f1 = f1_score(y_va, m.predict(X_va), average="macro")
        rows.append({**{k: str(v) for k, v in cfg.items()}, "val_macro_f1": round(f1, 4)})
        if f1 > best + 1e-9:
            best, best_cfg = f1, cfg
    return best_cfg, best, rows


def top_features(model: Pipeline, k: int = 15) -> dict:
    """Most class-indicative features: log P(w|pos) - log P(w|neg)."""
    vec, nb = model.named_steps["vec"], model.named_steps["nb"]
    names = np.array(vec.get_feature_names_out())
    diff = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    order = np.argsort(diff)
    return {"negative": list(names[order[:k]]), "positive": list(names[order[-k:][::-1]])}


def mean_embedding(token_lists, glove, weights: dict | None = None) -> np.ndarray:
    """Average (optionally IDF-weighted) GloVe vector per document."""
    out = np.zeros((len(token_lists), glove.dim), dtype=np.float32)
    for i, toks in enumerate(token_lists):
        vecs, ws = [], []
        for t in toks:
            if t in glove:
                vecs.append(glove[t])
                ws.append(weights.get(t, 1.0) if weights else 1.0)
        if vecs:
            out[i] = np.average(np.vstack(vecs), axis=0, weights=ws)
    return out


def embedding_logreg(X_tr, y_tr, X_va, y_va, Cs=(0.1, 1.0, 10.0), seed=42):
    """Logistic regression on mean GloVe vectors - the 'embeddings' arm of the
    BoW vs TF-IDF vs embeddings representation comparison."""
    best, best_m, best_c = -1, None, None
    for c in Cs:
        m = LogisticRegression(C=c, max_iter=2000, random_state=seed).fit(X_tr, y_tr)
        f1 = f1_score(y_va, m.predict(X_va), average="macro")
        if f1 > best:
            best, best_m, best_c = f1, m, c
    return best_m, best_c, best
