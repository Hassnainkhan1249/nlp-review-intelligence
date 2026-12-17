"""Write report/Model_Card.md from outputs/results.json."""
import json, sys
from pathlib import Path
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "outputs/results.json").read_text().replace("NaN", "null"))
M = json.loads((ROOT / "data/manual_faithfulness.json").read_text())
tm, qa = R["test_metrics"], R["qa"]
ret = {r["retriever"]: r for r in R["retrieval"]["metrics"]}
bias = {r["model"]: r for r in R["bias"]["summary"]}
can = {r["setting"]: r for r in R["privacy_canary"]["summary"]}
v = [x["verdict"] for x in M.values()]
e = "electra_small_finetuned"
md = f"""# Model Card - Trustworthy Review Intelligence (COMP-441 CCP)

**Owner:** Fatima (Reg. No. B23F0001CS038) - PAF-IAST, Fall 2026 - academic prototype, not for production.

## System
* **Sentiment classifier (recommended):** `google/electra-small-discriminator` fine-tuned on 3,200 Amazon Polarity reviews (2 epochs, 128 tokens, 3 seeds). Baselines: lexicon (VADER words + POS/negation rules), TF-IDF + Naive Bayes, BiLSTM + GloVe-300d.
* **QA:** retrieval-augmented generation over the 3,200 training reviews - TF-IDF retriever (k = 5), `google/flan-t5-base` generator, four abstention gates (score threshold, entity grounding, evidence check, claim verification), citations by review ID, regex + spaCy-NER privacy filter on inputs and outputs.

## Intended use
Product analysts summarising the sentiment of English product reviews and asking evidence-backed questions about an indexed review collection, with a human reading the cited reviews.

## Out of scope
Hiding, ranking or moderating individual reviews; any decision about a person; non-English, non-review or post-2013 product text without re-evaluation; medical, legal or safety claims; questions about products that are not in the index.

## Data
Amazon Review Polarity (Zhang et al., 2015; SNAP reviews up to 2013), Hugging Face `fancyzhx/amazon_polarity` commit `{R['data']['provenance']['commit'][:12]}`; 4,000-review stratified subset, 80/10/10 split (seed 42). Binary labels; 3-star reviews excluded by the dataset authors. Only review IDs are redistributed.

## Performance (held-out test, 400 reviews)
| Model | Accuracy | Macro-F1 |
|---|---|---|
""" + "\n".join(f"| {n} | {tm[m]['accuracy']:.1f}% | {tm[m]['macro_f1']:.1f}%" + (f" ± {tm[m]['macro_f1_std']:.1f}" if tm[m]['macro_f1_std'] else "") + " |"
                for m, n in [("lexicon_pos_negation", "Lexicon (POS + negation)"), ("tfidf_naive_bayes", "TF-IDF + Naive Bayes"),
                             ("bilstm_glove", "BiLSTM + GloVe (3 seeds)"), (e, "ELECTRA-small (3 seeds)")]) + f"""

RAG (20 questions): hit@5 {ret['tfidf']['hit_rate@5']:.2f} (TF-IDF) / {ret['embedding']['hit_rate@5']:.2f} (GloVe); answered {qa['answered_answerable']}/15 answerable; abstained {qa['abstained_unanswerable']}/5 unanswerable; {qa['citations_in_index']}/{qa['citations']} citations valid; manual check {v.count('supported')} supported, {v.count('partially supported')} partially, {v.count('not supported')} not supported.

## Fairness, privacy, robustness
* Identity-term probe on neutral sentences: P(positive) gap across identity terms {bias[e]['max-min gap']:.2f} (ELECTRA), {bias['bilstm_glove']['max-min gap']:.2f} (BiLSTM); disability and race terms scored lowest by the BiLSTM; lexicon penalises "blind".
* Privacy filter removes {R['privacy']['detected']}/{R['privacy']['total']} synthetic identifiers (misses single first names); canary test leaks {can['privacy filter OFF']['leaked_identifiers']} identifiers without the filter, {can['privacy filter ON']['leaked_identifiers']} with it; over-redacts authors, artists and some product names.
* No validation-test distribution shift detected (trigram perplexity {R['ngram']['table'][1]['val_ppl']:.1f} vs {R['ngram']['table'][1]['test_ppl']:.1f}).

## Limitations
Errors concentrate on mixed reviews with a late verdict, sarcasm/meta-reviews, implicit complaints and long reviews (ELECTRA truncates at 128 tokens). The RAG evidence check can accept a loosely related review (one unsupported answer); FLAN-T5-base answers are short and often copy one review; {qa['false_abstentions']}/15 answerable questions were refused. Small test sets (400 reviews, 20 questions) give wide confidence intervals.

## Recommended deployment conditions
Keep a human in the loop and show citations; keep abstention gates and the privacy filter on (whitelist public names); re-run slice, bias and canary tests after every retraining; monitor per-group score gaps and perplexity of incoming reviews for drift; re-evaluate before use on current products.
"""
(ROOT / "report").mkdir(exist_ok=True)
(ROOT / "report/Model_Card.md").write_text(md)
print("model card written")
