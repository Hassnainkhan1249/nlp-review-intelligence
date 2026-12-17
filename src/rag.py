"""Retrieval-augmented question answering over the *training* reviews.

Retrievers
----------
* TfidfRetriever  - sparse vector-space model: lemmatised, stop-word-free
  tokens, sublinear TF-IDF, cosine similarity.
* EmbeddingRetriever - dense: IDF-weighted mean of GloVe vectors for the
  question and every review, cosine similarity.  Helps when the question and
  the review use different words (vocabulary mismatch: "cost" vs "price").

Generator
---------
google/flan-t5-base (Chung et al. 2022), greedy decoding (deterministic).
It is used for three steps, each prompted only with retrieved review text:

1. evidence check - "Does this review help answer the question?" (yes/no)
   for each of the top-k reviews; P(yes) is read from the first-token logits.
2. answer generation - from the supporting reviews only, each prefixed with
   its review ID.
3. claim verification - "Does the review support this answer?" for every
   cited review; citations that fail are dropped.

Abstention ("Insufficient evidence in the indexed reviews.") happens when the
best retrieval score is below `tau`, when no review passes the evidence check,
when the generator itself says the reviews do not answer, or when no cited
review supports the generated answer.  `tau` and `gamma` are tuned on a
separate set of tuning questions, never on the 20 evaluation questions.

Definition of a "supported answer" (assumption stated in the report): every
claim in the answer is stated or directly implied by at least one cited
review; the answer must not add product facts that appear in no cited review.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config as C
from .hf import from_pretrained
from .preprocess import preprocess, stop_words, tokenize, normalize

ABSTAIN_TEXT = "Insufficient evidence in the indexed reviews to answer this question."


def _ret_tokens(text: str, lemma: bool) -> list[str]:
    toks = preprocess(text, morph="lemma" if lemma else "none", remove_stop=True,
                      negation=False, placeholders=True)
    return [t for t in toks if not t.endswith("token")]


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, ids, texts, token_cache=None):
        self.ids = list(ids)
        toks = token_cache if token_cache is not None else [_ret_tokens(t, True) for t in texts]
        self.vec = TfidfVectorizer(analyzer=lambda x: x, sublinear_tf=True, min_df=1, norm="l2")
        self.M = self.vec.fit_transform(toks)

    def search(self, query: str, k: int = 5):
        q = self.vec.transform([_ret_tokens(query, True)])
        s = (self.M @ q.T).toarray().ravel()
        top = np.argsort(-s, kind="stable")[:k]
        return [(self.ids[i], float(s[i])) for i in top]


class EmbeddingRetriever:
    name = "embedding"

    def __init__(self, ids, texts, glove, token_cache=None):
        self.ids, self.glove = list(ids), glove
        toks = token_cache if token_cache is not None else [_ret_tokens(t, False) for t in texts]
        df = Counter(w for t in toks for w in set(t))
        n = len(toks)
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
        self.default_idf = math.log(n + 1) + 1
        self.M = np.vstack([self._embed(t) for t in toks])

    def _embed(self, toks):
        vecs, ws = [], []
        for t in toks:
            if t in self.glove:
                vecs.append(self.glove[t])
                ws.append(self.idf.get(t, self.default_idf))
        if not vecs:
            return np.zeros(self.glove.dim, dtype=np.float32)
        v = np.average(np.vstack(vecs), axis=0, weights=ws)
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)

    def search(self, query: str, k: int = 5):
        q = self._embed(_ret_tokens(query, False))
        s = self.M @ q
        top = np.argsort(-s, kind="stable")[:k]
        return [(self.ids[i], float(s[i])) for i in top]


class Generator:
    """Thin wrapper around FLAN-T5 for yes/no scoring and greedy generation."""

    def __init__(self, name=C.GENERATOR_NAME):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = from_pretrained(AutoTokenizer, name)
        self.model = from_pretrained(AutoModelForSeq2SeqLM, name).eval()
        self.yes_id = self.tok("yes", add_special_tokens=False).input_ids[0]
        self.no_id = self.tok("no", add_special_tokens=False).input_ids[0]
        self.start = self.model.config.decoder_start_token_id

    @torch.no_grad()
    def yes_prob(self, prompts: list[str], bs: int = 8) -> list[float]:
        out = []
        for i in range(0, len(prompts), bs):
            enc = self.tok(prompts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=512)
            dec = torch.full((enc.input_ids.size(0), 1), self.start)
            logits = self.model(**enc, decoder_input_ids=dec).logits[:, 0, :]
            two = torch.stack([logits[:, self.yes_id], logits[:, self.no_id]], -1)
            out.extend(torch.softmax(two, -1)[:, 0].tolist())
        return out

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 80) -> str:
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
        ids = self.model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False,
                                  no_repeat_ngram_size=4)
        return self.tok.decode(ids[0], skip_special_tokens=True).strip()


def _short(text: str, n_words: int = 110) -> str:
    w = text.split()
    return " ".join(w[:n_words]) + (" ..." if len(w) > n_words else "")


@dataclass
class RAGAnswer:
    question_id: str
    question: str
    answer: str
    cited_review_ids: list
    abstained: bool
    reason: str = ""
    retrieved: list = field(default_factory=list)       # [(id, score)]
    evidence_probs: dict = field(default_factory=dict)  # id -> P(yes)
    raw_answer: str = ""
    verify_probs: dict = field(default_factory=dict)
    seconds: float = 0.0


class RAGSystem:
    def __init__(self, retriever, generator: Generator, texts: dict, privacy=None,
                 k: int = 5, tau: float = 0.0, gamma: float = 0.5, verify_threshold: float = 0.5,
                 entity_gate: bool = True):
        self.ret, self.gen, self.texts, self.pf = retriever, generator, texts, privacy
        self.k, self.tau, self.gamma, self.vt = k, tau, gamma, verify_threshold
        self.entity_gate = entity_gate

    def _clean(self, s: str) -> str:
        return self.pf.clean(s) if self.pf is not None else s

    def evidence(self, question: str):
        """Steps 0-1: retrieval + per-review evidence probabilities (cached by callers for tuning)."""
        q = self._clean(question)
        hits = self.ret.search(q, self.k)
        ctx = {rid: self._clean(_short(self.texts[rid])) for rid, _ in hits}
        prompts = [f"Review: {ctx[rid]}\n\nQuestion: {q}\n\nDoes the review contain information that "
                   f"answers the question? Answer yes or no." for rid, _ in hits]
        probs = dict(zip([rid for rid, _ in hits], self.gen.yes_prob(prompts)))
        return q, hits, ctx, probs

    def answer(self, qid: str, question: str, pre=None) -> RAGAnswer:
        t0 = time.time()
        q, hits, ctx, probs = pre if pre is not None else self.evidence(question)
        res = RAGAnswer(qid, question, ABSTAIN_TEXT, [], True, retrieved=hits, evidence_probs=probs)
        missing = missing_entities(question, [self.texts[rid] for rid, _ in hits]) if self.entity_gate else []
        if not hits or hits[0][1] < self.tau:
            res.reason = f"top retrieval score {hits[0][1]:.3f} < tau {self.tau:.3f}"
        elif missing:
            res.reason = f"named entity not found in retrieved reviews: {missing}"
        else:
            support = [rid for rid, _ in hits if probs[rid] >= self.gamma]
            if not support:
                res.reason = "no retrieved review passed the evidence check"
            else:
                # the generator sees numbered reviews only; review IDs are attached by the system
                context = "\n\n".join(f"Review {i + 1}: {ctx[rid]}" for i, rid in enumerate(support))
                prompt = context + f"\n\nQ: {q}\nGive a one-sentence answer that summarises the reviewers' experience:"
                raw = self.gen.generate(prompt, max_new_tokens=60)
                raw = re.split(r"\bReview \d+\s*:", raw)[0].strip()          # never echo the prompt layout
                raw = " ".join(re.split(r"(?<=[.!?])\s+", raw)[:2])             # at most two sentences
                res.raw_answer = raw
                if not raw or "insufficient evidence" in raw.lower():
                    res.reason = "generator reported insufficient evidence"
                else:
                    vprompts = [f"Review: {ctx[rid]}\n\nClaim: {raw}\n\nIs the claim supported by the review? "
                                f"Answer yes or no." for rid in support]
                    vp = dict(zip(support, self.gen.yes_prob(vprompts)))
                    res.verify_probs = vp
                    cited = [rid for rid in support if vp[rid] >= self.vt]
                    if not cited:
                        res.reason = "no cited review supports the generated answer"
                    else:
                        clean = self._clean(raw)
                        res.answer = f"{clean} [{', '.join(cited)}]"
                        res.cited_review_ids = cited
                        res.abstained = False
                        res.reason = "answered"
        res.seconds = time.time() - t0
        return res


_NLP = None


def question_entities(question: str) -> list[str]:
    """Proper-noun phrases in the question (e.g. 'Apple Watch Series 9', 'Kindle').
    Consecutive PROPN tokens (plus a following number / model code) form one phrase."""
    global _NLP
    if _NLP is None:
        import spacy
        _NLP = spacy.load(C.SPACY_MODEL)
    doc = _NLP(question)
    phrases, cur = [], []
    for tok in doc:
        is_code = bool(re.fullmatch(r"[A-Za-z]*\d+[A-Za-z\d]*", tok.text))
        is_name = tok.pos_ == "PROPN" or bool(re.search(r"[a-z][A-Z]", tok.text)) \
            or (tok.text.isupper() and len(tok.text) > 1 and tok.text.isalpha())
        if is_name or (cur and (is_code or tok.pos_ == "NUM")):
            cur.append(tok.text)
        else:
            if cur:
                phrases.append(" ".join(cur))
            cur = []
    if cur:
        phrases.append(" ".join(cur))
    return phrases


def _norm(s: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() + " "


def missing_entities(question: str, evidence_texts: list[str]) -> list[str]:
    """Entity-grounding gate: every proper-noun phrase of the question must occur
    (case/punctuation-insensitive) in at least one retrieved review."""
    ev = [_norm(t) for t in evidence_texts]
    return [p for p in question_entities(question) if not any(_norm(p) in e for e in ev)]


def hit_rate(retrieved: dict, gold: dict, k: int = 5) -> float:
    """retrieved: qid -> ranked ids; gold: qid -> set of ids."""
    qs = list(gold)
    return float(np.mean([len(set(retrieved[q][:k]) & set(gold[q])) > 0 for q in qs]))


def mrr(retrieved: dict, gold: dict, k: int = 5) -> float:
    out = []
    for q, g in gold.items():
        rr = 0.0
        for r, rid in enumerate(retrieved[q][:k], 1):
            if rid in g:
                rr = 1.0 / r
                break
        out.append(rr)
    return float(np.mean(out))


def recall_at_k(retrieved: dict, gold: dict, k: int = 5) -> float:
    return float(np.mean([len(set(retrieved[q][:k]) & set(g)) / len(g) for q, g in gold.items()]))
