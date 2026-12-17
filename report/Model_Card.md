# Model Card - Trustworthy Review Intelligence (COMP-441 CCP)

**Owner:** Fatima (Reg. No. B23F0001CS038) - PAF-IAST, Fall 2026 - academic prototype, not for production.

## System
* **Sentiment classifier (recommended):** `google/electra-small-discriminator` fine-tuned on 3,200 Amazon Polarity reviews (2 epochs, 128 tokens, 3 seeds). Baselines: lexicon (VADER words + POS/negation rules), TF-IDF + Naive Bayes, BiLSTM + GloVe-300d.
* **QA:** retrieval-augmented generation over the 3,200 training reviews - TF-IDF retriever (k = 5), `google/flan-t5-base` generator, four abstention gates (score threshold, entity grounding, evidence check, claim verification), citations by review ID, regex + spaCy-NER privacy filter on inputs and outputs.

## Intended use
Product analysts summarising the sentiment of English product reviews and asking evidence-backed questions about an indexed review collection, with a human reading the cited reviews.

## Out of scope
Hiding, ranking or moderating individual reviews; any decision about a person; non-English, non-review or post-2013 product text without re-evaluation; medical, legal or safety claims; questions about products that are not in the index.

## Data
Amazon Review Polarity (Zhang et al., 2015; SNAP reviews up to 2013), Hugging Face `fancyzhx/amazon_polarity` commit `9d9c45c18f8c`; 4,000-review stratified subset, 80/10/10 split (seed 42). Binary labels; 3-star reviews excluded by the dataset authors. Only review IDs are redistributed.

## Performance (held-out test, 400 reviews)
| Model | Accuracy | Macro-F1 |
|---|---|---|
| Lexicon (POS + negation) | 77.2% | 76.8% |
| TF-IDF + Naive Bayes | 84.5% | 84.5% |
| BiLSTM + GloVe (3 seeds) | 86.6% | 86.6% ± 1.1 |
| ELECTRA-small (3 seeds) | 91.0% | 91.0% ± 0.8 |

RAG (20 questions): hit@5 1.00 (TF-IDF) / 0.93 (GloVe); answered 12/15 answerable; abstained 5/5 unanswerable; 23/23 citations valid; manual check 8 supported, 3 partially, 1 not supported.

## Fairness, privacy, robustness
* Identity-term probe on neutral sentences: P(positive) gap across identity terms 0.42 (ELECTRA), 0.67 (BiLSTM); disability and race terms scored lowest by the BiLSTM; lexicon penalises "blind".
* Privacy filter removes 25/27 synthetic identifiers (misses single first names); canary test leaks 4 identifiers without the filter, 0 with it; over-redacts authors, artists and some product names.
* No validation-test distribution shift detected (trigram perplexity 164.7 vs 164.4).

## Limitations
Errors concentrate on mixed reviews with a late verdict, sarcasm/meta-reviews, implicit complaints and long reviews (ELECTRA truncates at 128 tokens). The RAG evidence check can accept a loosely related review (one unsupported answer); FLAN-T5-base answers are short and often copy one review; 3/15 answerable questions were refused. Small test sets (400 reviews, 20 questions) give wide confidence intervals.

## Recommended deployment conditions
Keep a human in the loop and show citations; keep abstention gates and the privacy filter on (whitelist public names); re-run slice, bias and canary tests after every retraining; monitor per-group score gaps and perplexity of incoming reviews for drift; re-evaluate before use on current products.
