"""Text preprocessing pipeline.

Steps (each one is switchable so it can be ablated):
1. Normalisation  - HTML unescape, strip tags, lower-case, squeeze elongated
   characters ("soooo" -> "soo"), unify quotes/apostrophes.
2. Regular expressions - replace URLs, e-mails, numbers and money with
   placeholder tokens so that rare surface forms do not explode the vocabulary
   (and personal identifiers never become features).
3. Tokenisation   - NLTK Treebank tokenizer (splits "don't" -> "do", "n't" so
   negation is an explicit token).
4. Stop-word removal (optional) - NLTK English list *minus* negations and
   contrast words, which carry sentiment.
5. Negation marking (optional) - add a NEG_ prefix to tokens that follow a
   negator until the next punctuation mark (Das & Chen 2001; Pang et al. 2002).
6. Stemming (Porter) or lemmatisation (WordNet + POS tags) - or neither.
"""
from __future__ import annotations

import html
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import TreebankWordTokenizer

NLTK_PACKAGES = ["punkt", "punkt_tab", "averaged_perceptron_tagger_eng", "wordnet",
                 "omw-1.4", "stopwords", "vader_lexicon"]


_NLTK_PATHS = {"punkt": "tokenizers/punkt", "punkt_tab": "tokenizers/punkt_tab",
               "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
               "wordnet": "corpora/wordnet", "omw-1.4": "corpora/omw-1.4", "stopwords": "corpora/stopwords",
               "vader_lexicon": "sentiment/vader_lexicon.zip"}


def ensure_nltk() -> None:
    """Download the NLTK resources that are not installed yet."""
    for pkg in NLTK_PACKAGES:
        try:
            nltk.data.find(_NLTK_PATHS[pkg])
        except LookupError:
            nltk.download(pkg, quiet=True)


NEGATORS = {"not", "no", "never", "n't", "nothing", "nobody", "none", "neither", "nor",
            "nowhere", "without", "cannot", "hardly", "barely", "scarcely", "dont", "didnt",
            "doesnt", "isnt", "wasnt", "wont", "cant", "couldnt", "shouldnt", "wouldnt"}
CONTRAST = {"but", "however", "although", "though", "yet", "except"}
CLAUSE_END = set(".,!?;:") | CONTRAST

_STOP = None


def stop_words() -> set[str]:
    global _STOP
    if _STOP is None:
        _STOP = set(stopwords.words("english")) - NEGATORS - CONTRAST - {
            "very", "too", "most", "more", "against", "only", "few", "over", "off"}
        _STOP -= {w for w in _STOP if "n't" in w or w.endswith("n")}  # keep don/isn/... fragments out
        _STOP |= {"'s", "'m", "'re", "'ve", "'d", "'ll"}
    return _STOP


# ---------------------------------------------------------------------------
# Regular expressions
# ---------------------------------------------------------------------------
RE_TAG = re.compile(r"<[^>]+>")
RE_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
RE_MONEY = re.compile(r"[$£€]\s?\d+(?:[.,]\d+)?")
RE_NUM = re.compile(r"\b\d+(?:[.,]\d+)?\b")
RE_ELONG = re.compile(r"(\w)\1{2,}")          # 3+ repeats of a char -> 2
RE_PUNCT_REPEAT = re.compile(r"([!?.])\1+")    # "!!!" -> "!"
RE_SPACE = re.compile(r"\s+")
RE_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "`": "'"})

_tok = TreebankWordTokenizer()
_stem = PorterStemmer()
_lem = WordNetLemmatizer()


def normalize(text: str, placeholders: bool = True) -> str:
    text = html.unescape(text).translate(RE_QUOTES)
    text = RE_TAG.sub(" ", text)
    if placeholders:
        text = RE_URL.sub(" URLTOKEN ", text)
        text = RE_EMAIL.sub(" EMAILTOKEN ", text)
        text = RE_MONEY.sub(" MONEYTOKEN ", text)
        text = RE_NUM.sub(" NUMTOKEN ", text)
    text = RE_ELONG.sub(r"\1\1", text)
    text = RE_PUNCT_REPEAT.sub(r"\1", text)
    text = text.lower()
    return RE_SPACE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    toks = []
    for sent in nltk.sent_tokenize(text):
        toks.extend(_tok.tokenize(sent))
    return toks


def mark_negation(tokens: list[str]) -> list[str]:
    out, neg = [], False
    for t in tokens:
        if t in CLAUSE_END:
            neg = False
            out.append(t)
            continue
        out.append("NEG_" + t if neg else t)
        if t in NEGATORS:
            neg = True
    return out


def _wn_pos(tag: str):
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "N": wordnet.NOUN, "R": wordnet.ADV}.get(tag[:1], wordnet.NOUN)


@lru_cache(maxsize=200000)
def _stem_word(w: str) -> str:
    return _stem.stem(w)


def lemmatize(tokens: list[str]) -> list[str]:
    tagged = nltk.pos_tag(tokens)
    return [_lem.lemmatize(w, _wn_pos(p)) for w, p in tagged]


def preprocess(text: str, morph: str = "lemma", remove_stop: bool = False,
               negation: bool = True, placeholders: bool = True,
               keep_punct: bool = False) -> list[str]:
    """Full pipeline. morph in {"none", "stem", "lemma"}."""
    toks = tokenize(normalize(text, placeholders))
    if morph == "lemma":
        toks = lemmatize(toks)
    elif morph == "stem":
        toks = [_stem_word(t) for t in toks]
    if negation:
        toks = mark_negation(toks)
    if remove_stop:
        sw = stop_words()
        toks = [t for t in toks if t not in sw and not (t.startswith("NEG_") and t[4:] in sw)]
    if not keep_punct:
        toks = [t for t in toks if re.search(r"\w", t)]
    return toks


# Named configurations used in the notebook / ablation table
PIPELINES = {
    "minimal (lower+tokenise)": dict(morph="none", remove_stop=False, negation=False, placeholders=False),
    "+regex placeholders": dict(morph="none", remove_stop=False, negation=False, placeholders=True),
    "+negation marking": dict(morph="none", remove_stop=False, negation=True, placeholders=True),
    "+stemming": dict(morph="stem", remove_stop=False, negation=True, placeholders=True),
    "+lemmatisation": dict(morph="lemma", remove_stop=False, negation=True, placeholders=True),
    "+lemmatisation +stopwords removed": dict(morph="lemma", remove_stop=True, negation=True, placeholders=True),
}


def run_pipeline(texts, **kw) -> list[list[str]]:
    return [preprocess(t, **kw) for t in texts]
