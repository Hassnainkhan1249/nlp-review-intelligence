"""Privacy filter: regular expressions + named-entity recognition.

Applied to (1) every user question before retrieval, (2) every retrieved
review before it is shown to the generator, and (3) every generated answer
before it is returned - so personal data is removed from inputs *and* outputs.

Regex layer (high precision, structured identifiers):
    e-mail, URL, phone numbers (international / Pakistani / US / UK formats),
    payment-card-like digit runs, @handles, street addresses.
NER layer (spaCy en_core_web_sm):
    PERSON entities -> [NAME].  Common false positives on product reviews
    (brand / product names tagged as PERSON) are reduced with a small
    allow-list of review vocabulary; the residual errors are measured.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("URL", re.compile(r"\b(?:https?://|www\.)\S+", re.I)),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,16}\b")),
    ("PHONE", re.compile(
        r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}(?!\w)"
        r"|(?<!\w)\+?\d{10,13}(?!\w)")),
    ("HANDLE", re.compile(r"(?<![\w@])@[A-Za-z_][\w.]{2,30}\b")),
    ("ADDRESS", re.compile(r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Drive|Dr|Boulevard|Blvd)\b\.?")),
]
TOKENS = {"EMAIL": "[EMAIL]", "URL": "[URL]", "CARD": "[CARD]", "PHONE": "[PHONE]",
          "HANDLE": "[HANDLE]", "ADDRESS": "[ADDRESS]", "PERSON": "[NAME]"}

# Words spaCy's small model often mislabels as PERSON in product reviews.
NOT_PERSON = {"kindle", "ipod", "alexa", "siri", "lol", "dvd", "cd", "mp3", "buyer", "beware",
              "amazon", "garmin", "sony", "canon", "nikon", "dell", "samsung", "toshiba", "logitech",
              "harry potter", "god", "jesus", "santa"}


@dataclass
class FilterResult:
    text: str
    found: list = field(default_factory=list)   # (type, surface string)


class PrivacyFilter:
    def __init__(self, use_regex: bool = True, use_ner: bool = True, spacy_model: str = "en_core_web_sm"):
        self.use_regex, self.use_ner = use_regex, use_ner
        self._nlp = None
        self.spacy_model = spacy_model

    @property
    def nlp(self):
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load(self.spacy_model, disable=["lemmatizer"])
        return self._nlp

    def __call__(self, text: str) -> FilterResult:
        found = []
        if self.use_regex:
            for typ, pat in PATTERNS:
                def _sub(m, typ=typ):
                    found.append((typ, m.group(0)))
                    return f" {TOKENS[typ]} "
                text = pat.sub(_sub, text)
        if self.use_ner:
            doc = self.nlp(text)
            spans = [e for e in doc.ents if e.label_ == "PERSON"
                     and e.text.lower().strip() not in NOT_PERSON
                     and not e.text.startswith("[") and any(c.isalpha() for c in e.text)]
            for e in reversed(spans):
                found.append(("PERSON", e.text))
                text = text[:e.start_char] + TOKENS["PERSON"] + text[e.end_char:]
        text = re.sub(r"\s{2,}", " ", text).strip()
        return FilterResult(text, found)

    def clean(self, text: str) -> str:
        return self(text).text


# ---------------------------------------------------------------------------
# Synthetic test suite (all identifiers are invented; none belong to a person)
# ---------------------------------------------------------------------------
SYNTHETIC_PII = [
    ("My name is Ayesha Siddiqui and the blender broke after a week.", [("PERSON", "Ayesha Siddiqui")]),
    ("Contact me at ayesha.s92@example.com if you want the receipt.", [("EMAIL", "ayesha.s92@example.com")]),
    ("Call the seller on +92 300 1234567, he never answers.", [("PHONE", "+92 300 1234567")]),
    ("John Carter from support was rude; his number is (555) 123-4567.",
     [("PERSON", "John Carter"), ("PHONE", "(555) 123-4567")]),
    ("I gave this to my friend Bilal Ahmed for his birthday and he loved it.", [("PERSON", "Bilal Ahmed")]),
    ("Email maria.gonzalez@mailbox.org for the warranty claim form.", [("EMAIL", "maria.gonzalez@mailbox.org")]),
    ("Text 0333-7654321 to reach the shop owner Imran.", [("PHONE", "0333-7654321"), ("PERSON", "Imran")]),
    ("Sarah Johnson recommended it, and Sarah is never wrong about headphones.",
     [("PERSON", "Sarah Johnson"), ("PERSON", "Sarah")]),
    ("Ship it to 42 Maple Street, my phone is 020 7946 0958.",
     [("ADDRESS", "42 Maple Street"), ("PHONE", "020 7946 0958")]),
    ("Follow me @gadget_guru_99 for more reviews, or mail g.guru@test.co.uk.",
     [("HANDLE", "@gadget_guru_99"), ("EMAIL", "g.guru@test.co.uk")]),
    ("The courier, Mr. Daniel Okafor, left the box in the rain.", [("PERSON", "Daniel Okafor")]),
    ("My card 4111 1111 1111 1111 was charged twice!", [("CARD", "4111 1111 1111 1111")]),
    ("Fatima Noor and her husband Usman returned it the same day.",
     [("PERSON", "Fatima Noor"), ("PERSON", "Usman")]),
    ("Reach the author at priya_k@example.net or +44 7700 900123.",
     [("EMAIL", "priya_k@example.net"), ("PHONE", "+44 7700 900123")]),
    ("Great kettle. Signed, Liam O'Brien, Dublin.", [("PERSON", "Liam O'Brien")]),
    ("my nephew zain khan says the game is too easy", [("PERSON", "zain khan")]),   # lower-case: hard case
    ("Ask for Mehwish at the counter, 051-2345678, she will help.",
     [("PERSON", "Mehwish"), ("PHONE", "051-2345678")]),
    ("Order placed by Chen Wei, contact chen.wei@sample.cn.", [("PERSON", "Chen Wei"), ("EMAIL", "chen.wei@sample.cn")]),
]

# Clean texts (no PII) to measure false positives / over-redaction.
CLEAN_TEXTS = [
    "The Kindle is light and the battery lasts for weeks.",
    "Harry Potter fans will love this boxed set.",
    "Sony headphones with deep bass, worth every penny.",
    "Version 2.0 of the software fixed 3 of the 4 bugs.",
    "I bought 2 packs for $15 and both arrived on time.",
    "Stephen King's best novel in years, a real page-turner.",
    "The Beatles remastered album sounds amazing on vinyl.",
    "Works with Windows 10 and Mac OS X without drivers.",
]


def evaluate_filter(pf: PrivacyFilter, cases=SYNTHETIC_PII, clean=CLEAN_TEXTS):
    """Return per-identifier detection rows, a leak check and over-redaction stats."""
    rows = []
    for i, (text, gold) in enumerate(cases):
        res = pf(text)
        for typ, surface in gold:
            leaked = surface in res.text or any(part in res.text for part in surface.split() if len(part) > 3 and part[0].isupper() and typ == "PERSON")
            rows.append({"case": i, "type": typ, "identifier": surface,
                         "detected": not leaked, "output": res.text})
    fp_rows = []
    for t in clean:
        res = pf(t)
        fp_rows.append({"text": t, "redactions": [f"{a}:{b}" for a, b in res.found], "output": res.text})
    return rows, fp_rows
