"""Lexicon-based sentiment classifier with POS and negation handling.

Lexicon: the VADER valence lexicon (Hutto & Gilbert 2014, MIT licence) - about
7,500 English words with human-rated valence in [-4, +4].  Only the word list
is used; the scoring rules below are our own so that the POS and negation
behaviour is explicit and tunable:

* POS weighting - adjectives (JJ*) carry most evaluative meaning in reviews, so
  their valence is multiplied by `w_adj`; adverbs by `w_adv`, verbs by `w_verb`
  and nouns by `w_noun` (nouns such as "problem" or "fun" are less reliable).
* Negation - a negator (not, n't, never, no, without, ...) flips and damps the
  valence of the next sentiment word(s) inside the same clause, up to
  `neg_window` tokens ("not good" -> negative, "not bad" -> mildly positive).
* Intensifiers / down-toners - "very", "extremely" scale the next word up,
  "slightly", "somewhat" scale it down.
* Contrast - words after "but"/"however" get weight `w_after_but`, words before
  them `w_before_but`, because the clause after a contrast usually carries the
  reviewer's final verdict (mixed reviews).
* Neutral / mixed reviews - the corpus has no neutral class (3-star reviews were
  removed by its authors).  A review whose normalised score lies within
  +/- `neutral_band` is flagged "mixed/neutral" (reported separately); for the
  binary metrics it is assigned with the decision threshold `theta` tuned on
  validation data.  Reviews with no lexicon word at all get score 0.
"""
from __future__ import annotations

import itertools
import math

import nltk
import numpy as np
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import TreebankWordTokenizer
from sklearn.metrics import f1_score

from .preprocess import NEGATORS, normalize

CONTRAST = {"but", "however", "although", "though", "yet"}
BOOST = {"very": 1.3, "extremely": 1.5, "really": 1.25, "so": 1.2, "too": 1.15, "absolutely": 1.4,
         "totally": 1.3, "completely": 1.3, "highly": 1.3, "incredibly": 1.4, "super": 1.3,
         "most": 1.2, "truly": 1.25, "quite": 1.1}
DAMP = {"slightly": 0.6, "somewhat": 0.7, "barely": 0.5, "kinda": 0.7, "kind": 0.85, "bit": 0.8, "little": 0.85}
PUNCT_END = set(".!?;:")

_tok = TreebankWordTokenizer()


class LexiconClassifier:
    def __init__(self, w_adj=1.5, w_adv=1.0, w_verb=1.0, w_noun=0.6, neg_window=3, neg_factor=-0.75,
                 w_after_but=1.5, w_before_but=0.6, theta=0.0, neutral_band=0.05,
                 use_pos=True, use_negation=True, use_contrast=True):
        self.lex = SentimentIntensityAnalyzer().lexicon
        self.params = dict(w_adj=w_adj, w_adv=w_adv, w_verb=w_verb, w_noun=w_noun, neg_window=neg_window,
                           neg_factor=neg_factor, w_after_but=w_after_but, w_before_but=w_before_but,
                           theta=theta, neutral_band=neutral_band, use_pos=use_pos,
                           use_negation=use_negation, use_contrast=use_contrast)
        self._tag_cache: dict[str, list] = {}

    # -- tagging is the slow part, so cache it per text ----------------------
    def _tagged(self, text: str):
        if text not in self._tag_cache:
            toks = []
            for s in nltk.sent_tokenize(normalize(text, placeholders=False)):
                toks.extend(_tok.tokenize(s))
            self._tag_cache[text] = nltk.pos_tag(toks)
        return self._tag_cache[text]

    def _pos_weight(self, tag: str) -> float:
        p = self.params
        if not p["use_pos"]:
            return 1.0
        if tag.startswith("JJ"):
            return p["w_adj"]
        if tag.startswith("RB"):
            return p["w_adv"]
        if tag.startswith("VB"):
            return p["w_verb"]
        if tag.startswith("NN"):
            return p["w_noun"]
        return 1.0

    def score_one(self, text: str, explain: bool = False):
        p = self.params
        tagged = self._tagged(text)
        # locate the last contrast word: clause weighting for mixed reviews
        last_but = max([i for i, (w, _) in enumerate(tagged) if w in CONTRAST], default=-1)
        total, n_hits, neg_left, boost, trace = 0.0, 0, 0, 1.0, []
        for i, (w, tag) in enumerate(tagged):
            if w in PUNCT_END or w == "," or w in CONTRAST:
                neg_left = 0
                boost = 1.0
                continue
            if p["use_negation"] and w in NEGATORS:
                neg_left = p["neg_window"]
                continue
            if w in BOOST:
                boost = BOOST[w]
                continue
            if w in DAMP:
                boost = DAMP[w]
                continue
            val = self.lex.get(w)
            if val is None:
                if neg_left:
                    neg_left -= 1
                continue
            v = val * self._pos_weight(tag) * boost
            if neg_left:
                v *= p["neg_factor"]
                neg_left = 0          # a negator scopes over the first sentiment word it meets
            if p["use_contrast"] and last_but >= 0:
                v *= p["w_after_but"] if i > last_but else p["w_before_but"]
            total += v
            n_hits += 1
            boost = 1.0
            if explain:
                trace.append((w, tag, round(v, 2)))
        # length-normalised score in (-1, 1), as in VADER's normalisation
        norm = total / math.sqrt(total * total + 15.0) if n_hits else 0.0
        return (norm, trace) if explain else norm

    def scores(self, texts) -> np.ndarray:
        return np.array([self.score_one(t) for t in texts])

    def predict(self, texts) -> np.ndarray:
        return (self.scores(texts) > self.params["theta"]).astype(int)

    def mixed_mask(self, texts) -> np.ndarray:
        return np.abs(self.scores(texts)) <= self.params["neutral_band"]

    # -- tuning on validation data only --------------------------------------
    def tune(self, texts, y, grid: dict) -> dict:
        y = np.asarray(y)
        best, best_cfg, log = -1, None, []
        keys = list(grid)
        for combo in itertools.product(*[grid[k] for k in keys]):
            self.params.update(dict(zip(keys, combo)))
            s = self.scores(texts)
            # threshold: best of a small grid around 0
            for th in np.round(np.arange(-0.3, 0.31, 0.05), 2):
                f1 = f1_score(y, (s > th).astype(int), average="macro")
                log.append({**dict(zip(keys, combo)), "theta": th, "val_macro_f1": f1})
                if f1 > best + 1e-9:
                    best, best_cfg = f1, {**dict(zip(keys, combo)), "theta": float(th)}
        self.params.update(best_cfg)
        return {"best": best_cfg, "val_macro_f1": best, "log": log}
