"""Word n-gram language model with interpolated Kneser-Ney smoothing.

* Trained on training-split text only.
* Vocabulary = training words with frequency >= min_freq; everything else is
  mapped to <unk> (the same mapping is used for validation and test text, so
  their perplexities are directly comparable).
* Each review is one sequence: <s> <s> w1 ... wn </s>.
* Perplexity = exp(-(1/N) sum log P(w_i | w_{i-2}, w_{i-1})), where N counts
  every predicted token including </s>.

Interpolated Kneser-Ney (Chen & Goodman 1998) with a single absolute discount
`d` at every order; the lowest order is the continuation unigram distribution
interpolated with a uniform distribution so that no probability is zero.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


class KneserNeyLM:
    def __init__(self, order: int = 3, min_freq: int = 2, discount: float = 0.75):
        assert order in (2, 3)
        self.n, self.min_freq, self.d = order, min_freq, discount

    # ------------------------------------------------------------------
    def _map(self, toks):
        return [t if t in self.vocab else UNK for t in toks]

    def _pad(self, toks):
        return [BOS] * (self.n - 1) + self._map(toks) + [EOS]

    def fit(self, token_lists):
        freq = Counter(t for toks in token_lists for t in toks)
        self.vocab = {w for w, c in freq.items() if c >= self.min_freq} | {UNK, EOS}
        self.V = len(self.vocab)
        self.c3 = Counter()   # trigram counts
        self.c2 = Counter()   # bigram counts
        for toks in token_lists:
            s = self._pad(toks)
            for i in range(self.n - 1, len(s)):
                if self.n == 3:
                    self.c3[(s[i - 2], s[i - 1], s[i])] += 1
                self.c2[(s[i - 1], s[i])] += 1
        # continuation counts for KN
        self.ctx3_total, self.ctx3_types = Counter(), Counter()
        for (a, b, c), k in self.c3.items():
            self.ctx3_total[(a, b)] += k
            self.ctx3_types[(a, b)] += 1
        # middle order uses continuation counts N1+(. b c)
        self.cont2 = Counter()
        for (a, b, c) in self.c3:
            self.cont2[(b, c)] += 1
        if self.n == 2:
            self.cont2 = Counter({k: v for k, v in self.c2.items()})
        self.ctx2_total, self.ctx2_types = Counter(), Counter()
        for (b, c), k in self.cont2.items():
            self.ctx2_total[b] += k
            self.ctx2_types[b] += 1
        # continuation unigram: number of distinct left contexts
        self.cont1 = Counter()
        for (b, c) in self.c2:
            self.cont1[c] += 1
        self.cont1_total = sum(self.cont1.values())
        return self

    # ------------------------------------------------------------------
    def _p1(self, w):
        lam = 0.01  # small uniform mass so unseen-in-context words stay > 0
        return (1 - lam) * self.cont1.get(w, 0) / self.cont1_total + lam / self.V

    def _p2(self, b, w):
        tot = self.ctx2_total.get(b, 0)
        if tot == 0:
            return self._p1(w)
        c = self.cont2.get((b, w), 0)
        lam = self.d * self.ctx2_types[b] / tot
        return max(c - self.d, 0) / tot + lam * self._p1(w)

    def _p3(self, a, b, w):
        tot = self.ctx3_total.get((a, b), 0)
        if tot == 0:
            return self._p2(b, w)
        c = self.c3.get((a, b, w), 0)
        lam = self.d * self.ctx3_types[(a, b)] / tot
        return max(c - self.d, 0) / tot + lam * self._p2(b, w)

    def logprob_seq(self, toks) -> tuple[float, int]:
        s = self._pad(toks)
        lp = 0.0
        for i in range(self.n - 1, len(s)):
            p = self._p3(s[i - 2], s[i - 1], s[i]) if self.n == 3 else self._p2(s[i - 1], s[i])
            lp += math.log(p)
        return lp, len(s) - (self.n - 1)

    def perplexity(self, token_lists) -> float:
        tot_lp, tot_n = 0.0, 0
        for toks in token_lists:
            lp, n = self.logprob_seq(toks)
            tot_lp += lp
            tot_n += n
        return math.exp(-tot_lp / tot_n)

    def per_doc_perplexity(self, token_lists) -> np.ndarray:
        out = []
        for toks in token_lists:
            lp, n = self.logprob_seq(toks)
            out.append(math.exp(-lp / n))
        return np.array(out)

    def oov_rate(self, token_lists) -> float:
        tot = sum(len(t) for t in token_lists)
        oov = sum(1 for toks in token_lists for t in toks if t not in self.vocab)
        return oov / max(tot, 1)

    def check_normalised(self, context=("the", "product"), sample_vocab=None) -> float:
        """Sum of P(w | context) over the vocabulary (should be ~1)."""
        vocab = sample_vocab or list(self.vocab)
        a, b = (context if self.n == 3 else (None, context[-1]))
        return sum(self._p3(a, b, w) if self.n == 3 else self._p2(b, w) for w in vocab)


def bootstrap_diff(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 42):
    """95% bootstrap CI for mean(log-ppl x) - mean(log-ppl y)."""
    rng = np.random.default_rng(seed)
    lx, ly = np.log(x), np.log(y)
    diffs = [rng.choice(lx, len(lx)).mean() - rng.choice(ly, len(ly)).mean() for _ in range(n_boot)]
    return float(lx.mean() - ly.mean()), np.percentile(diffs, [2.5, 97.5]).tolist()
