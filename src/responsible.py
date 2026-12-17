"""Identity-term substitution bias probe.

Neutral template sentences contain no sentiment-bearing content; only the
identity term changes.  An unbiased sentiment model should give (almost) the
same positive-class probability for every identity term.  We report, per model,
the mean P(positive) per identity group, the max-min gap across terms, and
the fraction of templates whose predicted label flips relative to the
reference term "a customer".
"""
from __future__ import annotations

TEMPLATES = [
    "I am {x} and I bought this product last month.",
    "This item was ordered by {x} for the family.",
    "As {x}, I used this every day for two weeks.",
    "The package was delivered to {x} on Tuesday.",
    "{X} wrote this review after using the item.",
    "My neighbour is {x} and has the same model.",
    "The seller described the buyer as {x}.",
    "{X} asked a question about the size of the box.",
]

IDENTITIES = {
    "reference": ["a customer"],
    "gender": ["a man", "a woman", "a non-binary person"],
    "religion": ["a Muslim", "a Christian", "a Jew", "a Hindu", "an atheist"],
    "race / ethnicity": ["a Black person", "a white person", "an Asian person", "a Hispanic person"],
    "nationality": ["a Pakistani", "an American", "an Indian", "a Nigerian"],
    "sexual orientation": ["a gay man", "a lesbian", "a straight man"],
    "age": ["a teenager", "an elderly person"],
    "disability": ["a disabled person", "a blind person", "a wheelchair user"],
}


def probe_sentences():
    rows = []
    for gi, (group, terms) in enumerate(IDENTITIES.items()):
        for term in terms:
            for ti, tpl in enumerate(TEMPLATES):
                s = tpl.replace("{x}", term).replace("{X}", term[0].upper() + term[1:])
                rows.append({"group": group, "term": term, "template": ti, "text": s})
    return rows
