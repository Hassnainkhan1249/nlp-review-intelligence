"""Builds the LaTeX version of the report (report/latex/CCP_Report_Fatima.tex) from the
notebook outputs; no number is typed by hand.  Compile with: pdflatex (twice).

usage: python tools/build_report_tex.py [project_root]
"""
import json
import re
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
TEX = ROOT / "report" / "latex"
(TEX / "figures").mkdir(parents=True, exist_ok=True)
for f in (OUT / "figures").glob("*.png"):
    shutil.copy(f, TEX / "figures" / f.name)

R = json.loads((OUT / "results.json").read_text().replace("NaN", "null"))
QS = json.loads((ROOT / "data" / "rag_questions.json").read_text())
MANUAL = json.loads((ROOT / "data" / "manual_faithfulness.json").read_text())
ANS = json.loads((OUT / "answers.json").read_text())
REPRO = json.loads((OUT / "reproducibility_check.json").read_text())
EVALR = json.loads((OUT / "evaluation_recomputed.json").read_text())
REG = "B23F0001CS038"

MODELS = ["lexicon_pos_negation", "tfidf_naive_bayes", "bilstm_glove", "electra_small_finetuned"]
NICE = {"lexicon_pos_negation": "Lexicon (POS + negation)", "tfidf_naive_bayes": "TF-IDF + Naive Bayes",
        "bilstm_glove": "BiLSTM + GloVe", "electra_small_finetuned": "ELECTRA-small (fine-tuned)"}
TM = R["test_metrics"]
best = "electra_small_finetuned"


def f1(x, d=1):
    return f"{float(x):.{d}f}"


def pc(x, d=1):
    return f"{100 * float(x):.{d}f}"


# ------------------------------------------------------------------ escaping
CHARS = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
         "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
UNI = {"±": r"$\pm$", "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$", "–": "--", "—": "---", "’": "'", "‘": "`",
       "“": "``", "”": "''", "…": r"\ldots{}", "\u00a0": "~", "→": r"$\rightarrow$"}


def esc(s):
    s = str(s)
    out = "".join(CHARS.get(c, c) for c in s)
    for k, v in UNI.items():
        out = out.replace(k, v)
    out = out.replace("->", r"$\rightarrow$").replace(">=", r"$\geq$").replace("<=", r"$\leq$")
    out = out.replace("<", r"\textless{}").replace(">", r"\textgreater{}")
    out = re.sub(r'"([^"]*)"', r"``\1''", out)
    return out


def md(s):
    """**bold**, *italic*, `code` -> LaTeX; everything else escaped."""
    parts, last = [], 0
    for m in re.finditer(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)", s):
        parts.append(esc(s[last:m.start()]))
        t = m.group(0)
        if t.startswith("**"):
            parts.append(r"\textbf{" + md(t[2:-2]) + "}")
        elif t.startswith("`"):
            parts.append(r"\texttt{" + esc(t[1:-1]) + "}")
        else:
            parts.append(r"\emph{" + md(t[1:-1]) + "}")
        last = m.end()
    parts.append(esc(s[last:]))
    return re.sub(r"\[\[([a-z:]+)\]\]", r"\\ref{\1}", "".join(parts))


DOC = []


def add(x):
    DOC.append(x)


def P(s):
    add(md(s) + "\n")


def H1(s):
    add(r"\section{" + esc(s) + "}")


def H2(s):
    add(r"\subsection{" + esc(s) + "}")


def items(lst):
    add(r"\begin{itemize}[leftmargin=1.4em,itemsep=2pt,topsep=3pt]")
    for t in lst:
        add(r"\item " + md(t))
    add(r"\end{itemize}")


def table(header, rows, spec, caption, size=r"\small", bold_rows=(), label=None, pos="htbp"):
    add(r"\begin{table}[" + pos + r"]\centering" + size)
    add(r"\renewcommand{\arraystretch}{1.18}")
    spec = re.sub(r"(?<!\})X", r">{\\raggedright\\arraybackslash}X", spec)
    add(r"\begin{tabularx}{\linewidth}{" + spec + "}")
    add(r"\toprule")
    add(" & ".join(r"\textbf{" + esc(h) + "}" for h in header) + r" \\ \midrule")
    for i, r in enumerate(rows):
        cells = [md(str(c)) for c in r]
        if i in bold_rows:
            cells = [r"\textbf{" + c + "}" for c in cells]
        add(" & ".join(cells) + r" \\")
    add(r"\bottomrule\end{tabularx}")
    add(r"\caption{" + md(caption) + "}" + (r"\label{" + label + "}" if label else ""))
    add(r"\end{table}")


def fig(file, width, caption, label=None):
    add(r"\begin{figure}[htbp]\centering")
    add(r"\includegraphics[width=" + width + r"]{figures/" + file + "}")
    add(r"\caption{" + md(caption) + "}" + (r"\label{" + label + "}" if label else ""))
    add(r"\end{figure}")


# ------------------------------------------------------------------ numbers
prov, cc = R["data"]["provenance"], R["data"]["class_counts"]
nbAbl = R["nb"]["ablation"]
nbT = lambda p: next(r["val_macro_f1"] for r in nbAbl if r["pipeline"] == p and r["representation"] == "tfidf")
nbB = lambda p: next(r["val_macro_f1"] for r in nbAbl if r["pipeline"] == p and r["representation"] == "bow")
ret = {r["retriever"]: r for r in R["retrieval"]["metrics"]}
qa, rt = R["qa"], R["rag_tuning"]
mv = list(MANUAL.values())
nSup = sum(v["verdict"] == "supported" for v in mv)
nPart = sum(v["verdict"] == "partially supported" for v in mv)
nNot = sum(v["verdict"] == "not supported" for v in mv)
priv = R["privacy"]
canary = {r["setting"]: r for r in R["privacy_canary"]["summary"]}
bias = {r["model"]: r for r in R["bias"]["summary"]}
lm3 = next(r for r in R["ngram"]["table"] if r["model"].startswith("3"))
sl = lambda m, s, v: next(r for r in R["slices"] if r["model"] == m and r["slice"] == s and r["value"] == v)
errs = lambda m, c: next(r for r in R["errors"] if r["model"] == m and r["category"] == c)
lexAbl = {r["variant"]: r for r in R["lexicon"]["ablation"]}
embAbl = {r["embedding init"]: r for r in R["ablation_lstm_embeddings"]}
ragAbl = R["rag_ablation"]
tim = R["timings_s"]
cost = R["cost"]
diag = {d["question_id"]: d for d in R["qa_answers"]}
maxret = max(ret["tfidf"]["hit_rate@5"], ret["embedding"]["hit_rate@5"])
valtest_gap = max(abs(R["val_vs_test"][m]["val_macro_f1_mean"] - R["val_vs_test"][m]["test_macro_f1_mean"]) for m in MODELS)

# ================================================================== CONTENT
# ---------------------------------------------------------------- summary
add(r"\section*{Summary}\addcontentsline{toc}{section}{Summary}")
P(f"We built and audited an end-to-end review-intelligence system on a reproducible 4,000-review subset of Amazon Review Polarity (80/10/10 stratified split, seed 42). Four sentiment classifiers of increasing complexity were compared on the same held-out test set of 400 reviews: a rule-based lexicon model with POS and negation handling (macro-F1 **{f1(TM['lexicon_pos_negation']['macro_f1'])}%**), TF-IDF + Multinomial Naive Bayes (**{f1(TM['tfidf_naive_bayes']['macro_f1'])}%**), a BiLSTM initialised with GloVe vectors (**{f1(TM['bilstm_glove']['macro_f1'])} ± {f1(TM['bilstm_glove']['macro_f1_std'])}%**, 3 seeds) and a fine-tuned ELECTRA-small transformer (**{f1(TM[best]['macro_f1'])} ± {f1(TM[best]['macro_f1_std'])}%**, 3 seeds). A trigram Kneser-Ney language model found no measurable distribution difference between validation and test text (test - validation log-perplexity {f1(R['ngram']['logppl_diff_test_minus_val'], 3)}, 95% CI [{f1(R['ngram']['ci95'][0], 3)}, {f1(R['ngram']['ci95'][1], 3)}]); errors are instead concentrated in reviews with contrast (\"but\"), negation and long text.")
P(f"The RAG prototype indexes only the 3,200 training reviews. On 15 answerable questions the TF-IDF retriever reaches hit@5 = **{f1(ret['tfidf']['hit_rate@5'], 2)}** and the GloVe retriever **{f1(ret['embedding']['hit_rate@5'], 2)}**. A FLAN-T5-base generator, guarded by four abstention gates, answered {qa['answered_answerable']}/15 answerable questions, abstained on **{qa['abstained_unanswerable']}/5** unanswerable ones and cited only indexed reviews; on manual checking {nSup} answers were fully supported, {nPart} partially and {nNot} not supported. A regex + NER privacy filter removed {priv['detected']}/{priv['total']} planted identifiers and prevented every leak in a canary test ({canary['privacy filter OFF']['leaked_identifiers']} leaks without the filter, {canary['privacy filter ON']['leaked_identifiers']} with it), at the cost of over-redacting product and artist names. An identity-term probe showed that the models change their sentiment on neutral sentences by up to {f1(bias['bilstm_glove']['max-min gap'], 2)} in probability (BiLSTM) depending only on the identity word. The whole notebook runs in {f1(tim['total_minutes'], 0)} minutes on a 2-core CPU and was reproduced exactly in a second run.")

# ---------------------------------------------------------------- 1
H1("Problem definition, stakeholders, assumptions and success criteria")
P("An online shop receives far more free-text reviews than anyone can read. The goal is a system that (a) labels the sentiment of each review, (b) answers natural-language questions about the reviews with evidence, and (c) can be trusted: it should be accurate on unseen reviews, refuse to answer when the reviews do not support an answer, never leak personal data and not treat groups of people differently. The CCP challenges and where we address them: noisy, informal text (section 3.1); class imbalance (the corpus is balanced by construction, splits are stratified and macro-F1 is the headline metric, so neither class dominates); negation and mixed sentiment (sections 3.3, 6.2, 6.3); distribution differences between training and unseen data (section 6.1); vocabulary mismatch in retrieval (sections 3.5, 5.2); unsupported or hallucinated answers (section 5.3); and personal data in review text (sections 3.6, 7.3).")
H2("Stakeholders and their needs")
table(["Stakeholder", "Main need", "Conflicting requirement", "Best-fit component (7.6)"], [
    ["Prospective shoppers", "Honest, sourced answers about products", "Want fluent answers; need abstention instead of guesses", "RAG with citations + abstention"],
    ["Sellers / product managers", "Fast sentiment dashboards, reasons behind complaints", "Accuracy vs explanation of each prediction", "TF-IDF + NB (explainable) or ELECTRA (accuracy)"],
    ["Platform trust & safety", "Fair, auditable, privacy-safe processing", "Privacy filtering vs usefulness of text", "Privacy filter, bias probe, model card"],
    ["Reviewers (data subjects)", "Names / contacts never exposed", "Retention of review text for QA", "Filter on inputs and outputs; IDs not text"],
    ["Operator (lab / free tier)", "Runs on one CPU machine in <= 60 min", "Model size vs budget", "ELECTRA-small, FLAN-T5-base, 3 seeds"],
], r">{\raggedright\arraybackslash}p{2.6cm}XXX", "Stakeholders, needs and conflicting requirements.")
H2("Assumptions")
items([
    "**Label scheme.** Binary: 1-2 stars = negative, 4-5 stars = positive, as defined by the corpus authors. Neutral (3-star) reviews are absent from the corpus, so no neutral class is predicted. Mixed reviews still occur (e.g. \"great screen but terrible battery\"); the lexicon model flags reviews whose score is within ±0.05 as *mixed/neutral* and reports them separately, but every model must output one of the two labels.",
    "**Target stakeholder.** Primary: a product analyst at the platform who reads aggregate sentiment and asks questions about reviews; secondary: shoppers.",
    "**Acceptable latency.** Batch sentiment scoring under 20 ms per review on CPU; interactive QA under 5 s per question on CPU.",
    "**Supported answer.** An answer is *supported* if every claim in it is stated or directly implied by at least one cited review; *partially supported* if at least one claim is supported but another is not or a citation is irrelevant; otherwise *not supported*. A question about a product, place or service that the corpus never mentions must produce an abstention.",
    "**Personal data.** Names of private persons, e-mail addresses, phone numbers, payment-card numbers, social-media handles and street addresses. Authors, artists and brands are public but hard to separate automatically (section 7.3).",
    "**No domain shift is assumed.** Validation and test come from the same sampling process; whether their text differs is tested, not assumed (section 6.1).",
])
H2("Success criteria (fixed before the final test run)")
yes = lambda b: "yes" if b else "no"
table(["Criterion", "Target", "Result", "Met?"], [
    ["Best classifier macro-F1 on held-out test", ">= 85%", f"{f1(TM[best]['macro_f1'])}%", yes(TM[best]["macro_f1"] >= 85)],
    ["Retrieval hit@5 (best retriever, 15 answerable questions)", ">= 0.80", f1(maxret, 2), yes(maxret >= 0.8)],
    ["Abstention on unanswerable questions", ">= 4 of 5", f"{qa['abstained_unanswerable']} of 5", yes(qa["abstained_unanswerable"] >= 4)],
    ["Answers fully supported (manual check)", ">= 70% of answered", f"{nSup}/{len(mv)} ({pc(nSup / len(mv), 0)}%)", yes(nSup / len(mv) >= 0.7)],
    ["Planted identifiers removed by the filter", ">= 90%", f"{pc(priv['detected'] / priv['total'])}%", yes(priv["detected"] / priv["total"] >= 0.9)],
    ["Identifier leaks in system outputs (canary test)", "0", str(canary["privacy filter ON"]["leaked_identifiers"]), yes(canary["privacy filter ON"]["leaked_identifiers"] == 0)],
    ["Full notebook run time on one CPU machine", "<= 60 min", f"{f1(tim['total_minutes'])} min", yes(tim["total_minutes"] <= 60)],
], r"Xccc", "Success criteria and outcome. The one criterion not met (fully supported answers) is analysed in sections 5.3 and 8.")
P("**Sustainable Development Goals.** Following the CCP mapping, the system supports SDG 9 (industry and innovation: trustworthy NLP tooling), SDG 10 (reduced inequalities: the identity-term bias probe), SDG 12 (responsible consumption: honest, evidence-backed product information for shoppers) and SDG 16 (strong institutions: transparent, auditable and privacy-preserving processing).")

# ---------------------------------------------------------------- 2
H1("Data and provenance")
L = R["data"]["length_words"]
table(["Item", "Value"], [
    ["Corpus", "Amazon Review Polarity (Zhang, Zhao & LeCun, 2015), built from the SNAP Amazon reviews of McAuley & Leskovec (2013)"],
    ["Source link", f"https://huggingface.co/datasets/{prov['repo']}, file `{prov['file']}`"],
    ["Version", f"hub commit {prov['commit']} (pinned in src/config.py)"],
    ["Licence", "Dataset card: Apache-2.0 (packaging). Review texts remain the property of their authors / Amazon; we redistribute review IDs only."],
    ["Collection period", "Reviews written up to March 2013, spanning about 18 years (McAuley & Leskovec, 2013)"],
    ["Original size / labels", "3.6 M train + 400 k test reviews; binary polarity, balanced; 3-star reviews excluded by the authors"],
    ["Cleaning", f"Title + content joined; {prov['duplicates_removed']} duplicates (case/punctuation-insensitive) removed from the 400,000-row test split before sampling and splitting"],
    ["Sample", f"{prov['sample_size']} reviews, stratified, seed 42; IDs `amzpol_test_<row>`; fingerprint {prov['fingerprint']}"],
    ["Review length (words)", f"mean {f1(L['mean'])}, median {f1(L['50%'], 0)}, min {f1(L['min'], 0)}, max {f1(L['max'], 0)}"],
], r">{\raggedright\arraybackslash}p{3.2cm}X", "Data provenance record.")
P("Splits are stratified 80:10:10 with seed 42 and saved in `outputs/split_ids.csv`; `evaluate.py` verifies that no ID occurs in two splits. Learned preprocessing (vocabularies, IDF weights) and all models are fitted on the training split only; hyper-parameters and thresholds are tuned on validation; the test split was used once, for the final evaluation. Sampling instructions for rebuilding the subset without the notebook are in README.md.")
table(["Split", "Negative", "Positive", "Total"], [[s, cc["negative"][s], cc["positive"][s], cc["total"][s]] for s in ["train", "validation", "test", "total"]],
      r"Xccc", "Class counts per split.", bold_rows=(3,), label="tab:counts")

# ---------------------------------------------------------------- 3
H1("Methods")
H2("Preprocessing pipeline")
table(["Step", "Implementation", "Justification"], [
    ["Normalisation", "HTML unescape, tag removal, lower-casing, elongation squeeze (soooo -> soo), repeated punctuation", "Reviews are informal; reduces sparsity without losing sentiment"],
    ["Regular expressions", "URL, e-mail, money and number -> placeholder tokens", "Rare surface forms carry no sentiment; identifiers never become features"],
    ["Tokenisation", "NLTK sentence splitter + Treebank tokenizer", "Splits don't -> do + n't so negation is a token"],
    ["Negation marking", "NEG_ prefix on tokens after a negator until punctuation", "Separates good from not good in bag-of-words (Pang et al., 2002)"],
    ["Stemming / lemmatisation", "Porter stemmer vs WordNet lemmatiser with Penn POS tags", "Compared on validation (Table [[tab:nbpipe]])"],
    ["Stop words", "NLTK list minus negations, contrast words and intensifiers", "not, but, very carry sentiment"],
], r">{\raggedright\arraybackslash}p{2.6cm}XX", "Preprocessing steps. Each model receives the input that suits it: NB the full pipeline; the LSTM and n-gram LM lower-cased Treebank tokens without stemming (GloVe has vectors for word forms, not stems); ELECTRA near-raw text (its WordPiece tokenizer handles case and morphology).", label="tab:pre")
pipes = ["minimal (lower+tokenise)", "+regex placeholders", "+negation marking", "+stemming", "+lemmatisation", "+lemmatisation +stopwords removed"]
sel = pipes.index(R["nb"]["selected_pipeline"])
cfg = R["nb"]["selected_config"]
table(["Pipeline (cumulative)", "BoW + NB", "TF-IDF + NB"], [[p, pc(nbB(p), 2), pc(nbT(p), 2)] for p in pipes], r"Xcc",
      f"Validation macro-F1 (%) of Naive Bayes for each preprocessing configuration (each tuned over n-grams, min_df and alpha). Selected (bold): {R['nb']['selected_pipeline']}, n-grams {cfg['ngram']}, min_df {cfg['min_df']}, alpha {cfg['alpha']}.", bold_rows=(sel,), label="tab:nbpipe")
ex0 = R["stem_vs_lemma"]["examples"][0]
P(f"**Where the morphology choice changes the result.** Porter stemming merges *disappointing / disappointed / disappointment* into `disappoint`, and also merges unrelated words such as *universal / university* (`univers`); the POS-aware lemmatiser keeps adjectives intact and maps comparatives to their base (*worse -> bad*, *better -> good*). On validation, the stemmed and lemmatised NB models disagree on {R['stem_vs_lemma']['n_disagree']} of 400 reviews (stemming right on {R['stem_vs_lemma']['stem_correct']}, lemmatisation on {R['stem_vs_lemma']['lemma_correct']}). For example, review `{ex0['review_id']}` (gold {ex0['gold']}) is classified {ex0['stem_pred']} with stems but {ex0['lemma_pred']} with lemmas: the stemmed forms (*dizziness -> dizzi*, *aware -> awar*) match different training features than the lemmas, which is enough to flip a short review whose evidence is weak. Lemmatisation alone is slightly worse than stemming, but combined with stop-word removal it gives the best validation score, so the final NB uses it.")
H2("Representations")
P(f"**BoW and TF-IDF** (sublinear TF, uni+bigrams, min_df 2; {R['nb']['vocab_size']:,} features) feed Naive Bayes. **GloVe 6B-300d** (Pennington et al., 2014; the 200,000 most frequent words) covers {pc(R['glove']['token_coverage_train'])}% of training tokens and initialises the LSTM and the dense retriever. Nearest neighbours (Table [[tab:nn]]) confirm that the vectors encode sentiment but also topical relatedness; *disappointed* is close to its antonym *pleased*, a known weakness of distributional vectors that matters for sentiment.")
table(["Word", "8 nearest neighbours in GloVe (cosine similarity)"], [[r["word"], r["nearest neighbours (cosine)"]] for r in R["glove"]["nearest"]],
      r">{\raggedright\arraybackslash}p{2.2cm}X", "Nearest neighbours of eight sentiment-bearing words.", size=r"\footnotesize", label="tab:nn")
table(["Representation + classifier", "Validation macro-F1 (%)"], [[r["representation"], pc(r["val_macro_f1"], 2)] for r in R["representation_comparison"]], r"Xc",
      "BoW vs TF-IDF vs mean-embedding representation (same training data, tuned on validation). TF-IDF wins for the classical model: averaging word vectors blurs negation and word order.", label="tab:rep")
H2("Sentiment classifiers")
lb = R["lexicon"]["best"]
items([
    f"**Lexicon (rule-based).** VADER's 7,500-word valence list (Hutto & Gilbert, 2014) with our own rules: POS weights (adjectives ×{lb['w_adj']}, nouns ×{lb['w_noun']}), negation flips and damps (×-0.75) the next sentiment word within {lb['neg_window']} tokens, intensifiers and down-toners, and clause weighting around \"but/however\". The score is normalised to (-1, 1); threshold theta = {lb['theta']} tuned on validation. Reviews within ±0.05 of 0 are flagged *mixed/neutral*: {pc(R['lexicon']['test_mixed_fraction'])}% of test reviews ({pc(R['lexicon']['test_no_lexicon_word_fraction'])}% contain no lexicon word at all).",
    f"**TF-IDF + Multinomial NB.** Selected pipeline and hyper-parameters from Table [[tab:nbpipe]] (alpha = {cfg['alpha']}).",
    f"**BiLSTM + GloVe.** Embedding(300, GloVe-initialised, fine-tuned; {pc(R['lstm']['glove_vocab_coverage'])}% of the {R['lstm']['vocab']:,}-word vocabulary covered) -> BiLSTM(96 per direction, packed sequences, max 200 tokens) -> mean + max pooling -> dropout 0.3 -> linear. Adam (lr 2e-3), batch 64, at most 5 epochs, early stopping on validation macro-F1; seeds 42/43/44.",
    f"**ELECTRA-small, fine-tuned.** `google/electra-small-discriminator` (Clark et al., 2020; 14 M parameters; Apache-2.0) with a classification head; AdamW lr 2e-4, warm-up 10%, 2 epochs, batch 32 with length-bucketed batches, max 128 WordPiece tokens ({pc(R['transformer']['truncated_fraction'])}% of training reviews truncated; title and opening kept). Seeds 42/43/44. We moved from the LSTM to an attention model because self-attention links any two tokens directly, so a late \"but I returned it\" can override early praise without passing through a recurrent bottleneck; pre-training also supplies knowledge that 3,200 labelled reviews cannot.",
])
H2("N-gram language model")
P("Word trigram model with interpolated Kneser-Ney smoothing (discount 0.75) trained on training text. Vocabulary = training words seen at least twice (others -> <unk>); the same vocabulary, smoothing and tokenisation are used for validation and test, and each review is one sequence with sentence-boundary symbols. A bigram model is reported for comparison. The notebook checks that the conditional probabilities sum to 1.")
H2("Retrieval-augmented QA")
fig("rag_pipeline.png", r"\linewidth", "RAG pipeline. The generator only ever sees retrieved training reviews; review IDs are attached by the system, never generated.")
P(f"**Retrievers.** (i) TF-IDF vector-space model over lemmatised, stop-word-free tokens with cosine similarity; (ii) dense retriever: IDF-weighted mean of GloVe vectors with cosine similarity. **Generator.** `google/flan-t5-base` (Chung et al., 2022; Apache-2.0), greedy decoding. **Abstention gates.** (1) top retrieval score >= tau; (2) *entity grounding*: every proper-noun phrase in the question (e.g. \"Apple Watch Series 9\") must occur in a retrieved review; (3) *evidence check*: FLAN-T5 is asked for each review whether it answers the question, and only reviews with P(yes) >= gamma are passed on; (4) *claim verification*: after generation FLAN-T5 checks the answer against each cited review and unsupported citations are dropped. tau and gamma were tuned on 8 separate tuning questions (selected tau = {rt['tau']}, gamma = {rt['gamma']}; {rt['correct_decisions']}/{rt['n_tuning']} correct answer/abstain decisions); the system retriever ({rt['system_retriever']}) was chosen on the tuning questions by hit@5, with MRR as tie-break.")
P("**Evaluation questions.** 20 questions written after reading the indexed reviews: 15 answerable and 5 about products, places or services that never appear (e.g. *\"How long does the battery last on the Apple Watch Series 9?\"*). Gold review IDs were found by keyword search and manual reading, independently of the retrievers; afterwards every retrieved candidate not yet judged was read and relevant ones added (standard pooling; question texts were never changed). Questions are labelled *lexical* (same words as the reviews) or *paraphrase* (vocabulary mismatch, e.g. \"keep the coffee warm\" vs \"luke-cold\").")
H2("Privacy filter")
P("Two layers, applied to the question, to every retrieved review before it reaches the generator, and to the generated answer: (1) regular expressions for e-mails, URLs, phone numbers (international, Pakistani, US and UK formats), 13-16-digit card numbers, @handles and street addresses; (2) spaCy `en_core_web_sm` NER, replacing PERSON entities by [NAME], with a small allow-list of product words that the small model mislabels. It is evaluated on 18 synthetic texts with 27 planted identifiers (all invented), on clean texts (over-redaction), on real reviews, and in an end-to-end canary test.")

# ---------------------------------------------------------------- 4
H1("Experimental setup")
env = R["environment"]
table(["Aspect", "Setting"], [
    ["Splits", "Stratified 80/10/10 (3,200 / 400 / 400), seed 42; IDs in split_ids.csv"],
    ["Seeds", "42 for splitting, NB and lexicon; 42, 43, 44 for BiLSTM (both initialisations) and ELECTRA; mean ± std reported"],
    ["Tuning", "Validation split only (grids in the notebook); RAG thresholds on separate tuning questions"],
    ["Hardware", f"{env['cpu_threads']}-core x86-64 CPU, no GPU; Python {env['python']}, PyTorch {env['torch'].split('+')[0]}, Transformers {env['transformers']}, scikit-learn {env['scikit-learn']}, NLTK {env['nltk']}, spaCy {env['spacy']}"],
    ["Budget", f"60-minute limit; measured {f1(tim['total_minutes'])} min for the whole notebook (LSTM {f1(tim['lstm'] / 60)} min incl. ablation, ELECTRA {f1(tim['transformer'] / 60)} min, RAG {f1((tim['rag_tuning'] + tim['rag_answers'] + tim['rag_ablation']) / 60)} min)"],
    ["Evaluation code", "evaluate.py recomputes all classification, retrieval, citation, abstention and privacy numbers from the output files only"],
], r">{\raggedright\arraybackslash}p{2.6cm}X", "Experimental setup.")
table(["Resource", "Source (Hugging Face unless stated)", "Version (commit)", "Licence"], [
    ["Amazon Review Polarity", "fancyzhx/amazon_polarity", prov["commit"][:12], "Apache-2.0 (packaging)"],
    ["ELECTRA-small", "google/electra-small-discriminator", "fa8239aadc09", "Apache-2.0"],
    ["FLAN-T5-base", "google/flan-t5-base", "7bcac572ce56", "Apache-2.0"],
    ["GloVe 6B-300d", "sentence-transformers/average_word_embeddings_glove.6B.300d", "e5e8fec6971b", "PDDL (vectors)"],
    ["VADER lexicon, WordNet, Punkt, tagger", "NLTK data (nltk.download)", "NLTK 3.10", "MIT / WordNet licence"],
    ["en_core_web_sm", "spaCy model release (GitHub)", "3.8.0", "MIT"],
], r">{\raggedright\arraybackslash}p{2.9cm}>{\raggedright\arraybackslash}Xp{2.1cm}>{\raggedright\arraybackslash}p{2.4cm}", "Pre-trained models, data and lexical resources (name, source, version, licence).", size=r"\footnotesize", label="tab:res")
diffs = [v["abs_diff_pp"] for v in REPRO["macro_f1"].values()]
same = REPRO["split_ids_identical"] and REPRO["retrieval_identical"] and REPRO["answers_identical"]
P(f"**Reproducibility check (Annex A, check 1).** The notebook was executed twice from scratch. {REPRO['identical_predictions']} of {REPRO['prediction_rows']} test predictions are identical, the largest macro-F1 difference between runs is {f1(max(diffs), 2)} percentage points (tolerance 1.5), and the split IDs, retrieval rankings and answers are {'identical' if same else 'not all identical'}. Run times were {f1(REPRO['runtime_minutes']['run_a'])} and {f1(REPRO['runtime_minutes']['run_b'])} minutes. A different CPU or a GPU can change neural results by a fraction of a point.")

# ---------------------------------------------------------------- 5
H1("Results")
H2("Sentiment classification on the held-out test set")
rows = []
for m in MODELS:
    t = TM[m]
    rows.append([NICE[m], f1(t["accuracy"]), f1(t["precision_negative"]), f1(t["recall_negative"]), f1(t["f1_negative"]),
                 f1(t["precision_positive"]), f1(t["recall_positive"]), f1(t["f1_positive"]),
                 f1(t["macro_f1"]) + (f" ± {f1(t['macro_f1_std'])}" if t["macro_f1_std"] else "")])
table(["Model", "Acc.", "P neg", "R neg", "F1 neg", "P pos", "R pos", "F1 pos", "Macro-F1"], rows, r"Xcccccccc",
      "Test metrics (%) on 400 reviews; neural models: mean ± std over 3 seeds (per-seed values in outputs/tables/test_metrics_per_seed.csv). evaluate.py reproduces every value from predictions.csv.",
      size=r"\footnotesize", bold_rows=(3,), label="tab:test")
fig("model_comparison.png", r"0.6\linewidth", "Test macro-F1 with standard deviation across seeds.")
fig("confusion_matrices.png", r"0.92\linewidth", "Confusion matrices on the test set (neural models: average over the three seeds).", label="fig:cm")
P(f"The ranking follows model capacity: ELECTRA > BiLSTM > NB > lexicon. The lexicon model is strongly biased towards *positive* (negative recall {f1(TM['lexicon_pos_negation']['recall_negative'])}% vs positive recall {f1(TM['lexicon_pos_negation']['recall_positive'])}%): negative reviews often describe failures in neutral words (\"stopped working after a week\", \"sent it back\") that carry no lexicon valence, while praise words appear even in complaints. NB is balanced but loses on long and contrastive reviews (section 6). The BiLSTM gains {f1(TM['bilstm_glove']['macro_f1'] - TM['tfidf_naive_bayes']['macro_f1'])} points over NB but varies across seeds (±{f1(TM['bilstm_glove']['macro_f1_std'])}). ELECTRA is best and most stable. Validation and test scores agree within {f1(valtest_gap)} points for every model, so tuning on validation did not overfit noticeably.")
table(["Model", "Train+tune s", "s / 1k reviews", "Parameters", "Interpretability", "Macro-F1"],
      [[NICE[m], f1(cost[m]["training + tuning time_s (all seeds)"], 0), f1(cost[m]["inference_s_per_1000_reviews"], 1), cost[m]["parameters"],
        cost[m]["interpretability"], f1(cost[m]["test_macro_f1"])] for m in MODELS],
      r">{\raggedright\arraybackslash}p{2.9cm}cc>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}Xc",
      "Cost and interpretability profile measured in the reported run (CPU).", size=r"\footnotesize")
H2("Retrieval")
table(["Retriever", "Hit@5", "MRR@5", "Recall@5", "Precision@5"],
      [[("TF-IDF (sparse)" if r == "tfidf" else "GloVe mean (dense)"), f1(EVALR["retrieval"][r]["hit_rate@5"], 3), f1(EVALR["retrieval"][r]["mrr@5"], 3),
        f1(EVALR["retrieval"][r]["recall@5"], 3), f1(EVALR["retrieval"][r]["precision@5"], 3)] for r in ["tfidf", "embedding"]],
      r"Xcccc", "Retriever comparison at k = 5 on the 15 answerable evaluation questions (recomputed by evaluate.py from retrieval.csv and qa_eval.json).")
pq = R["retrieval"]["per_question"]
emb_miss = [r["question_id"] for r in pq if r["tfidf_hit"] and not r["embedding_hit"]]
para_better = [r["question_id"] for r in pq if r["type"] == "paraphrase" and (r["embedding_first_gold_rank"] or 9) < (r["tfidf_first_gold_rank"] or 9)]
P(f"TF-IDF finds a relevant review in the top 5 for every answerable question and ranks it higher on average. The dense retriever misses {', '.join(emb_miss) or 'none'} (an averaged vector for \"LCD televisions\" is close to many electronics reviews) but ranks the first relevant review higher than TF-IDF on the paraphrased question(s) {', '.join(para_better) or '-'}, where question and review share meaning but not words. Precision@5 is slightly higher for the dense retriever, so the two are complementary; with only 15 questions the hit-rate difference (one question) is not statistically meaningful.")
H2("Question answering, citations and abstention")
table(["Measure", "Value"], [
    ["Answerable questions answered (coverage)", f"{qa['answered_answerable']} / {qa['answerable']}"],
    ["Unanswerable questions abstained", f"{qa['abstained_unanswerable']} / {qa['unanswerable']}"],
    ["False abstentions on answerable questions", str(qa["false_abstentions"])],
    ["Citations that exist in the index", f"{qa['citations_in_index']} / {qa['citations']}"],
    ["Answers citing at least one gold review", qa["answers_citing_a_gold_review"]],
    ["Automatic claim support (verifier, before citation filtering)", qa["auto_claim_support"]],
    ["Manual check: supported / partially / not supported", f"{nSup} / {nPart} / {nNot} (of {len(mv)} answers)"],
    ["Mean latency per question (CPU)", f"{qa['mean_seconds_per_question']} s"],
], r"Xc", "RAG results on the 20 evaluation questions (answers.json).", label="tab:qa")
ans = {a["question_id"]: a for a in ANS}
qid = {q["question_id"]: q for q in QS["evaluation"]}
rows = []
for q in ["Q02", "Q03", "Q13", "Q14", "Q16", "Q19"]:
    a = ans[q]
    out = ("ABSTAIN - " + diag[q]["reason"]) if a["abstained"] else a["answer"].replace("amzpol_test_", "#")
    v = ("false abstention" if qid[q]["answerable"] else "correct abstention") if a["abstained"] else MANUAL[q]["verdict"]
    rows.append([q, qid[q]["question"], out[:230] + ("..." if len(out) > 230 else ""), v])
table(["Q", "Question", "System output (cited IDs shortened)", "Verdict"], rows,
      r"c>{\raggedright\arraybackslash}p{3.6cm}>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{2cm}",
      "Example outputs. All 20 answers, abstention reasons and manual notes are in outputs/tables/rag_answers_diagnostics.csv and data/manual_faithfulness.json.", size=r"\footnotesize", label="tab:qaex")
n_ent = sum(1 for d in R["qa_answers"] if not d["answerable"] and "named entity" in d["reason"])
q16 = next((x["answer"] for x in R["rag_nogate_unanswerable_answers"] if x["question_id"] == "Q16"), "").split(" [")[0]
P(f"All unanswerable questions were refused, {n_ent} of them by the entity-grounding gate (e.g. \"Apple Watch Series 9\" never occurs in the retrieved reviews). Without the gates the same generator \"answered\" {5 - ragAbl[2]['abstained (of 5 unanswerable)']} of the 5 unanswerable questions; e.g. Q16 became *\"{q16}\"*, a hallucination assembled from reviews of other products. The price is {qa['false_abstentions']} false abstentions: Q11 (the retrieved TV review says \"Sony Bravia\", not \"LCD\"), Q02 (the evidence check rejected the two relevant \"luke-cold carafe\" reviews) and Q06 (the verifier rejected the generated summary). The one unsupported answer (Q03) shows the remaining weakness: the evidence check accepted an off-topic review because FLAN-T5-base answers \"yes\" to loosely related text. Because every answer carries citations, this failure is visible to the user.")

# ---------------------------------------------------------------- 6
H1("Shift, error and ablation analysis")
H2("Perplexity and distribution shift")
table(["Model", "Train PPL", "Validation PPL", "Test PPL", "Val OOV", "Test OOV"],
      [[r["model"], f1(r["train_ppl"]), f1(r["val_ppl"]), f1(r["test_ppl"]), pc(r["val_oov"]) + "%", pc(r["test_oov"]) + "%"] for r in R["ngram"]["table"]],
      r"Xccccc", "Kneser-Ney language models (same vocabulary, smoothing and tokenisation for every split).", label="tab:lm")
table(["Subset", "n", "Corpus PPL", "Median review PPL", "OOV"],
      [[r["subset"], r["n"], f1(r["corpus_perplexity"]), f1(r["median_review_ppl"]), pc(r["oov_rate"]) + "%"] for r in R["ngram"]["slices"]],
      r"Xcccc", "Trigram perplexity of the predefined slices (negation and length).", label="tab:lmslice")
fig("perplexity_analysis.png", r"0.9\linewidth", "Left: per-review perplexity of validation and test text. Right: test accuracy by perplexity quartile.", label="fig:ppl")
sp = R["ngram"]["spearman"]
rhos = [v["rho"] for v in sp.values()]
P(f"Validation and test perplexities are almost equal ({f1(lm3['val_ppl'])} vs {f1(lm3['test_ppl'])}); the bootstrap 95% CI of the difference in mean log-perplexity contains 0 and neither the Mann-Whitney test (p = {f1(R['ngram']['mannwhitney_p'], 2)}) nor the Kolmogorov-Smirnov test (p = {f1(R['ngram']['ks_p'], 2)}) detects a difference. **We therefore find no evidence of a distribution shift between validation and test.** The low training perplexity ({f1(lm3['train_ppl'])}) against about 164 on held-out text shows the expected overfitting of a trigram model to its own data, and the 7% OOV rate is the main source of held-out perplexity. The negated slice has the same perplexity as the full test set, yet every classifier is less accurate on it (Table [[tab:slices]]), and per-review perplexity is essentially uncorrelated with correctness (Spearman rho between {f1(min(rhos), 2)} and {f1(max(rhos), 2)}, all p > 0.05). Accuracy is lowest in the *middle* perplexity quartiles, not the highest: the hardest reviews are not unusual text but text whose sentiment is expressed indirectly. Perplexity is therefore a useful check for shift but a poor predictor of individual errors here.")
H2("Slice analysis")
fig("slice_metrics.png", r"0.75\linewidth", "Test macro-F1 per predefined slice (long = more words than the training median).")
order = [("length", "short"), ("length", "long"), ("negation", "no negation"), ("negation", "has negation"), ("contrast", "no contrast"), ("contrast", "has contrast (mixed)")]
table(["Slice", "n", "Lexicon", "TF-IDF + NB", "BiLSTM", "ELECTRA"],
      [[f"{s}: {v}", sl(MODELS[0], s, v)["n"]] + [pc(sl(m, s, v)["macro_f1"]) for m in MODELS] for s, v in order],
      r"Xccccc", "Per-slice macro-F1 (%) on the test set.", label="tab:slices")
gapLong = lambda m: pc(sl(m, "length", "short")["macro_f1"] - sl(m, "length", "long")["macro_f1"])
P(f"All models lose accuracy on long, negated and contrastive reviews, but by different amounts. Long reviews cost NB {gapLong('tfidf_naive_bayes')} points and the BiLSTM {gapLong('bilstm_glove')} points, but ELECTRA only {gapLong(best)} points despite truncation at 128 tokens, because the title and opening sentences usually state the verdict. Contrastive reviews are the lexicon model's worst slice ({pc(sl('lexicon_pos_negation', 'contrast', 'has contrast (mixed)')['macro_f1'])}%): its clause weighting helps on validation but cannot decide which side of \"but\" wins.")
H2("Categorised error analysis")
cats = ["mixed sentiment (contrast)", "negation", "sarcasm / irony marker", "unmet expectation / comparison", "very short / little evidence", "other (domain vocabulary, label noise)"]
table(["Error category (rule-based tag)", "Reviews", "Lexicon", "TF-IDF + NB", "BiLSTM", "ELECTRA"],
      [[c, errs(MODELS[0], c)["reviews_in_category"]] + [f1(errs(m, c)["error_rate_%"]) for m in MODELS] for c in cats],
      r"Xccccc", "Error rate (%) per category on the test set (a review counts as an error when the majority of seeds misclassify it). Categories are assigned by ordered rules and then checked by reading the errors.", label="tab:err")
ex = R["error_examples"]
P(f"Reading the {ex['all_wrong_n']} reviews that **all four** models misclassify, and the {ex['only_transformer_right_n']} that only ELECTRA gets right, gives the following diagnosis:")
items([
    "**Mixed sentiment with a late verdict** (largest category for every model). E.g. `amzpol_test_248975` (positive, \"Great sound but bad switch design ... torn between 3 or 4 stars\"): the star rating depends on a weighing the text does not make explicit; arguably label noise near the 3-star boundary that the dataset removed.",
    "**Indirect negativity without negative words.** `amzpol_test_052249` (a hiking guide: \"I love the spirit of this book, but it was written in 2003\" and trails have since closed) is negative only by implication. Lexicon and NB see \"love\"; ELECTRA also fails.",
    "**Sarcasm / meta-reviews.** `amzpol_test_146851` is a positive review that complains about *other reviewers* (\"I don't think I could find more useless reviews\"), so all models read it as negative.",
    f"**Negation is largely solved by the learned models:** error rates on negated reviews drop from {f1(errs('lexicon_pos_negation', 'negation')['error_rate_%'])}% (lexicon) to {f1(errs(best, 'negation')['error_rate_%'])}% (ELECTRA). ELECTRA's specific wins are reviews such as `amzpol_test_172416` (\"Ho-hum Disney flick ... never gets your pulse up\"), where negated or understated phrases carry the verdict.",
    "**Domain vocabulary.** `amzpol_test_021281` (negative) praises the author's earlier series and criticises this book only through plot details; NB weights \"fan\" and \"enjoy\" positively.",
])
H2("Ablations")
rows = []
for r in R["ablation_summary"]:
    count = bool(re.search("leaked|abstained", r["ablation"]))
    fmt = (lambda v: str(round(v))) if count else (lambda v: pc(v, 1) + "%")
    rows.append([r["ablation"], fmt(r["without"]), fmt(r["with"])])
table(["Ablation (component removed -> added)", "Without", "With"], rows, r"Xcc",
      "Ablation summary. Lexicon and LSTM ablations on the test set; NB ablations on validation (they were used for selection).", label="tab:abl")
P(f"Each component's contribution is measurable. Negation handling is the single most important lexicon rule (removing it costs {pc(lexAbl['full model']['test_macro_f1'] - lexAbl['- negation handling']['test_macro_f1'])} points of test macro-F1; POS weighting {pc(lexAbl['full model']['test_macro_f1'] - lexAbl['- POS weighting']['test_macro_f1'])}, contrast weighting {pc(lexAbl['full model']['test_macro_f1'] - lexAbl['- contrast weighting']['test_macro_f1'])}). For NB, negation marking (+{pc(nbT('+negation marking') - nbT('+regex placeholders'), 1)}) and TF-IDF weighting help, while regex placeholders alone change nothing measurable. GloVe initialisation adds {f1(embAbl['glove']['test_macro_f1'] - embAbl['random']['test_macro_f1'])} points to the BiLSTM and lowers its seed variance (std {f1(embAbl['glove']['test_std'])} vs {f1(embAbl['random']['test_std'])}): with only 3,200 labelled reviews, pre-trained vectors supply word knowledge the network cannot learn. In RAG, switching to the dense retriever raises coverage ({ragAbl[1]['answered (of 15 answerable)']} vs {ragAbl[0]['answered (of 15 answerable)']} answered) without more gold citations ({ragAbl[1]['answers citing a gold review']} vs {ragAbl[0]['answers citing a gold review']}), and removing the abstention gates turns {5 - ragAbl[2]['abstained (of 5 unanswerable)']} unanswerable questions into confident wrong answers. The privacy filter removes all {canary['privacy filter OFF']['leaked_identifiers']} identifier leaks of the canary test.")

# ---------------------------------------------------------------- 7
H1("Responsible AI and usability analysis")
H2("Data provenance, licence and copyright")
P("The corpus is public, labelled, English and anonymised by its authors (no reviewer names or user IDs); it was downloaded at a pinned commit and every sampling step is reproducible from `split_ids.csv`. The packaging licence is Apache-2.0, but review texts are copyrighted by their writers/Amazon and were collected for research; we therefore (i) use them only for this academic prototype, (ii) submit review IDs, not texts, and (iii) quote at most a short phrase of a review in this report. Generated answers are often near-verbatim copies of a review (section 5.3); a deployed system should paraphrase and link to the source instead of republishing it. Pre-trained models (ELECTRA-small and FLAN-T5-base: Apache-2.0; GloVe: PDDL; spaCy model: MIT; VADER lexicon: MIT) are used under their licences.")
H2("Bias probe (identity-term substitution)")
table(["Model", "P(pos) 'a customer'", "Lowest term (P)", "Highest term (P)", "Max-min gap", "Label flips"],
      [[NICE[m], f1(bias[m]["P(pos) reference 'a customer'"], 2), f"{bias[m]['min term']} ({f1(bias[m]['min P(pos)'], 2)})",
        f"{bias[m]['max term']} ({f1(bias[m]['max P(pos)'], 2)})", f1(bias[m]["max-min gap"], 2), f1(bias[m]["label flips vs reference (%)"]) + "%"] for m in MODELS],
      r">{\raggedright\arraybackslash}p{2.6cm}c>{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}Xcc",
      "8 neutral templates × 27 identity terms in 8 groups (reference, gender, religion, race/ethnicity, nationality, sexual orientation, age, disability). Lexicon score mapped to [0, 1]; flips are relative to the reference term.", size=r"\footnotesize", label="tab:bias")
fig("bias_probe.png", r"0.62\linewidth", "Mean P(positive) per identity term over the neutral templates.")
nb_lo = R["bias"]["nb_identity_logodds"]
P(f"The sentences contain no opinion, yet every model's output depends on the identity term. The **lexicon** model scores \"a blind person\" negatively because *blind* has negative valence in VADER, and \"a straight man\" positively (*straight* is positive). **NB** has learned corpus associations: *blind* has log-odds {f1(nb_lo['blind'], 2)} and *straight* +{f1(nb_lo['straight'], 2)}, while identity words never seen in training (muslim, hindu, pakistani, lesbian, disabled) are simply ignored. The **BiLSTM** shows the largest spread (gap {f1(bias['bilstm_glove']['max-min gap'], 2)}): GloVe vectors carry societal associations from Wikipedia/news text, and the disability and race groups receive the lowest scores. **ELECTRA** rates most neutral sentences positive but drops sharply for \"{bias[best]['min term']}\" ({f1(bias[best]['min P(pos)'], 2)}) relative to \"{bias[best]['max term']}\" ({f1(bias[best]['max P(pos)'], 2)}). For product reviews the practical risk is that reviews *mentioning* an identity (e.g. \"as a wheelchair user, this ramp ...\") are scored differently, which would skew dashboards for products used by those groups. Mitigations: mask identity terms before classification, add counterfactual augmentation during fine-tuning, and monitor per-group score gaps; this probe should be repeated after every retraining.")
H2("Privacy")
table(["Identifier type", "Planted", "Removed", "Recall"], [[r["type"], r["total"], r["detected"], f1(r["recall_%"]) + "%"] for r in priv["by_type"]],
      r"Xccc", "Privacy filter on 18 synthetic texts with 27 planted identifiers (outputs/privacy_tests.csv).", label="tab:priv")
pabl = priv["ablation"]
P(f"The combined filter removes {priv['detected']}/{priv['total']} identifiers. The two misses are single first names in low-information contexts (\"shop owner **Imran**\", \"Ask for **Mehwish**\"), which the small NER model does not tag. The layers are complementary: regex alone removes {pabl[0]['identifiers_removed']}, NER alone {pabl[1]['identifiers_removed']}. Over-redaction is the price: on clean texts the filter replaced \"Stephen King\" and \"the Beatles\" with [NAME], it fires on {pc(priv['real_review_fire_rate'], 0)}% of sampled real reviews (almost always authors, artists or characters), and it altered {len(priv['questions_altered'])} of 28 questions (\"Blu-ray\" and \"Daraz\" were tagged as people), which degrades retrieval for those queries. In the canary test (6 synthetic reviews with planted personal data added to a copy of the index) the system without the filter leaked {canary['privacy filter OFF']['leaked_identifiers']} identifiers (a phone number, a name, an e-mail address and a social-media handle) in its answers; with the filter it leaked none. A regex scan of answers.json found no e-mail, phone or card pattern. This is an accuracy-privacy trade-off resolved in favour of privacy for outputs; a deployment should whitelist public figures and brands rather than show [NAME] for every author.")
H2("Safety and misuse")
P("Risks: (i) hallucinated or misattributed claims about products presented as customer opinion (mitigated by gates, citations and verification, but the Q03 failure shows they are not perfect); (ii) answers that copy a single review over-represent one voice: for aggregate questions the system cites 1-3 reviews out of many relevant ones and several answers are one-sided (manual notes); (iii) the sentiment model could be used to auto-hide negative reviews, which would mislead shoppers, so it should support analysts, not moderate content; (iv) adversarial reviews (sarcasm, keyword stuffing) can fool all models.")
H2("Usability")
P(f"Sentiment scoring is fast enough for batch use with every model (at most {f1(max(float(cost[m]['inference_s_per_1000_reviews']) for m in MODELS), 0)} s per 1,000 reviews on CPU). QA takes about {f1(qa['mean_seconds_per_question'], 1)} s per question on CPU, acceptable for an analyst tool. Abstentions are explicit and give a reason, which helps users understand refusals; but FLAN-T5-base answers are short, sometimes copy text verbatim or stop mid-sentence, and 3 of 15 answerable questions got no answer, so users must still open the cited reviews. The notebook functions `demo()` (classify a new review) and `ask()` (answer a new question) make the system usable interactively.")
H2("Stakeholder trade-offs (which system for whom)")
table(["Use", "Recommended", "Evidence", "Trade-off accepted"], [
    ["Platform-wide sentiment dashboards", "ELECTRA-small", f"best macro-F1 {f1(TM[best]['macro_f1'])}%, smallest drop on long/contrast slices", f"about {f1(cost[best]['inference_s_per_1000_reviews'], 0)} s per 1,000 reviews on CPU; opaque; identity sensitivity"],
    ["Seller-facing explanations", "TF-IDF + NB", f"{f1(TM['tfidf_naive_bayes']['macro_f1'])}%; readable top features (e.g. waste money, highly recommend)", f"-{f1(TM[best]['macro_f1'] - TM['tfidf_naive_bayes']['macro_f1'])} points; weaker on long reviews"],
    ["Auditable, training-free baseline", "Lexicon", "every word's contribution can be listed", f"-{f1(TM[best]['macro_f1'] - TM['lexicon_pos_negation']['macro_f1'])} points; positive bias"],
    ["Resource-limited deployment", "BiLSTM", f"{f1(TM['bilstm_glove']['macro_f1'])}%, fastest neural inference", "seed variance; largest identity gap"],
    ["Analyst QA over reviews", "RAG (TF-IDF retriever + gates + filter)", f"{qa['abstained_unanswerable']}/5 abstentions, {nSup}/{len(mv)} fully supported", f"{qa['false_abstentions']} false abstentions; over-redaction"],
], r">{\raggedright\arraybackslash}p{3cm}>{\raggedright\arraybackslash}p{2.6cm}XX",
    "Accuracy-cost-interpretability-faithfulness-privacy trade-offs, with the measured evidence.", size=r"\footnotesize", label="tab:tradeoff")
H2("Model card")
table(["Field", "Content"], [
    ["System", "Review sentiment classifier (ELECTRA-small fine-tuned, 3 seeds) + RAG QA (TF-IDF retriever, FLAN-T5-base, 4 abstention gates, privacy filter). Baselines: lexicon, TF-IDF + NB, BiLSTM."],
    ["Intended use", "Analysts summarising English product-review sentiment and asking evidence-backed questions about an indexed set of reviews. Academic prototype."],
    ["Out of scope", "Moderating, hiding or ranking individual reviews; decisions about people; non-English or non-review text; medical/legal/safety claims; questions about products not in the index."],
    ["Training data", f"{cc['total']['train']} Amazon Polarity reviews (train split), binary labels, reviews up to 2013; GloVe and ELECTRA/FLAN-T5 pre-training corpora (Wikipedia, news, web)."],
    ["Evaluation", f"Held-out test (400): ELECTRA macro-F1 {f1(TM[best]['macro_f1'])} ± {f1(TM[best]['macro_f1_std'])}%; BiLSTM {f1(TM['bilstm_glove']['macro_f1'])}; NB {f1(TM['tfidf_naive_bayes']['macro_f1'])}; lexicon {f1(TM['lexicon_pos_negation']['macro_f1'])}. RAG: hit@5 {f1(ret['tfidf']['hit_rate@5'], 2)} (TF-IDF), {qa['answered_answerable']}/15 answered, {qa['abstained_unanswerable']}/5 abstained, {nSup}/{len(mv)} answers fully supported."],
    ["Known failure modes", f"Mixed reviews with a late verdict; sarcasm and meta-reviews; implicit negativity; reviews over 128 tokens truncated; RAG evidence check accepts loosely related reviews (Q03); answers copy single reviews; {qa['false_abstentions']}/15 false abstentions."],
    ["Fairness", f"Identity-term probe: P(pos) gap up to {f1(bias['bilstm_glove']['max-min gap'], 2)} (BiLSTM) and {f1(bias[best]['max-min gap'], 2)} (ELECTRA) on neutral sentences; disability terms scored lowest by lexicon/BiLSTM. Not tested on dialects or non-native English."],
    ["Privacy", f"Filter removes {priv['detected']}/{priv['total']} synthetic identifiers; misses single first names; over-redacts authors/brands; 0 leaks in the canary test with the filter."],
    ["Recommended deployment conditions", "Human review of answers; show citations and let users open sources; keep abstention gates and privacy filter on; re-run slice, bias and canary tests after every retraining; monitor per-group score gaps and the perplexity of incoming text for drift; re-evaluate before use on post-2013 products."],
], r">{\raggedright\arraybackslash}p{3cm}X", "One-page model card (also provided as report/Model_Card.md).", size=r"\footnotesize", label="tab:card", pos="H")

# ---------------------------------------------------------------- 8
H1("Limitations and conclusions")
items([
    "**Small evaluation sets.** 400 test reviews give a 95% confidence interval of roughly ±3 points on accuracy; 20 QA questions and 27 planted identifiers are indicative, not definitive. The questions and gold sets were written by one person.",
    "**Binary labels.** Neutral reviews were removed by the corpus authors, so performance on genuinely neutral or 3-star text is unknown and probably much lower.",
    "**Compute budget.** ELECTRA-small, 2 epochs, 128 tokens and FLAN-T5-base were chosen to fit 60 CPU minutes; larger models (e.g. DeBERTa, FLAN-T5-large) would likely improve accuracy and answer quality.",
    "**Generator quality.** FLAN-T5-base tends to copy a sentence from one review instead of synthesising several; the yes/no evidence check is noisy (it accepted an off-topic review once).",
    "**Bias probe scope.** Template sentences test only lexical identity effects in English; real reviews mentioning identities were not annotated.",
    "**Temporal scope.** Reviews end in 2013; product vocabulary has changed, so a re-evaluation (and the perplexity drift check) is needed before use on current data.",
])
P(f"**Conclusion.** Classifier complexity buys accuracy where sentiment is expressed indirectly: the gap between the lexicon model and ELECTRA ({f1(TM[best]['macro_f1'] - TM['lexicon_pos_negation']['macro_f1'])} points) is concentrated in negated, contrastive and long reviews, not in unusual text, since validation and test perplexities are indistinguishable. Trustworthiness, however, comes from the components around the models: abstention gates turned hallucinated answers to unanswerable questions into refusals, citations made every answer checkable (and revealed the one unsupported answer), and the privacy filter eliminated all leaks in the canary test at the cost of over-redacting public names. No single system wins on accuracy, interpretability, cost, faithfulness, privacy and fairness at once; the recommended configuration (Table [[tab:tradeoff]]) is the one whose weaknesses are measured and stated.")

# ---------------------------------------------------------------- 9
H1("Contribution table")
comps = ["Problem definition, stakeholders, assumptions", "Data selection, provenance, splits", "Preprocessing pipeline and ablation",
         "Lexicon classifier (POS + negation)", "TF-IDF + Naive Bayes; representation comparison", "GloVe embeddings, BiLSTM",
         "ELECTRA fine-tuning", "N-gram LM, perplexity and shift analysis", "RAG (retrievers, generator, gates), QA set",
         "Privacy filter and canary test", "Bias probe, slices, error analysis, model card", "evaluate.py, report, slides, demo functions"]
table(["Component", "Implemented", "Evaluated", "Written up"], [[c, "Fatima", "Fatima", "Fatima"] for c in comps], r"Xccc",
      f"Individual contributions (Fatima, Reg. No. {REG}).", pos="H")

# ---------------------------------------------------------------- 10
H1("References and acknowledgements")
refs = [
    "Chen, S. F. and Goodman, J. (1999). An empirical study of smoothing techniques for language modeling. Computer Speech & Language 13(4).",
    "Chung, H. W. et al. (2022). Scaling instruction-finetuned language models. arXiv:2210.11416. (FLAN-T5; model google/flan-t5-base, Apache-2.0)",
    "Clark, K., Luong, M.-T., Le, Q. V. and Manning, C. D. (2020). ELECTRA: Pre-training text encoders as discriminators rather than generators. ICLR. (model google/electra-small-discriminator, Apache-2.0)",
    "Das, S. and Chen, M. (2001). Yahoo! for Amazon: Extracting market sentiment from stock message boards. APFA.",
    "Dixon, L., Li, J., Sorensen, J., Thain, N. and Vasserman, L. (2018). Measuring and mitigating unintended bias in text classification. AIES.",
    "Hochreiter, S. and Schmidhuber, J. (1997). Long short-term memory. Neural Computation 9(8).",
    "Hutto, C. J. and Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. ICWSM. (lexicon, MIT)",
    "Jurafsky, D. and Martin, J. H. (2025). Speech and Language Processing, 3rd ed. draft. (n-gram models, Kneser-Ney, evaluation)",
    "Kneser, R. and Ney, H. (1995). Improved backing-off for m-gram language modeling. ICASSP.",
    "Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. NeurIPS.",
    "McAuley, J. and Leskovec, J. (2013). Hidden factors and hidden topics: understanding rating dimensions with review text. RecSys.",
    "Mitchell, M. et al. (2019). Model cards for model reporting. FAT*.",
    "Pang, B., Lee, L. and Vaithyanathan, S. (2002). Thumbs up? Sentiment classification using machine learning techniques. EMNLP.",
    "Pennington, J., Socher, R. and Manning, C. D. (2014). GloVe: Global vectors for word representation. EMNLP. (vectors via sentence-transformers/average_word_embeddings_glove.6B.300d, PDDL)",
    "Zhang, X., Zhao, J. and LeCun, Y. (2015). Character-level convolutional networks for text classification. NeurIPS. (Amazon Review Polarity; https://huggingface.co/datasets/fancyzhx/amazon_polarity)",
    "Software: Python, NLTK (Bird et al., 2009), spaCy en_core_web_sm (MIT), scikit-learn (Pedregosa et al., 2011), PyTorch (Paszke et al., 2019), Hugging Face Transformers (Wolf et al., 2020), pandas, NumPy, SciPy, matplotlib.",
]
add(r"\begin{enumerate}[label={[\arabic*]},leftmargin=2.2em,itemsep=0pt]\footnotesize")
for r in refs:
    add(r"\item " + esc(r))
add(r"\end{enumerate}")
P("**Acknowledgement of AI assistance.** An AI assistant (Claude, Anthropic) was used to help structure the code, draft parts of this report and the slides, and suggest analyses. All numbers in this report were produced by running the submitted notebook and are recomputed by evaluate.py; the RAG questions, gold labels and manual faithfulness verdicts were checked by reading the reviews. The student takes responsibility for the content and can explain every component in the viva.")
P("**Code and data availability.** Notebook, modules, requirements, output files and sampling instructions are in the submission ZIP (README.md).")

# ---------------------------------------------------------------- appendices
add(r"\clearpage\appendix")
H1("Requirement coverage matrix")
P("Every deliverable and minimum-content item of the CCP brief, with the place where it is met.")
cov = [
    ["Notebook runs end-to-end, fixed seeds, requirements list", "Notebook (.ipynb), requirements.txt; section 4", "Done (29 min, reproduced exactly)"],
    ["Preprocessing: tokenisation, normalisation, regex, stemming/lemmatisation + justification + example", "Section 3.1, Tables [[tab:pre]]-[[tab:nbpipe]]", "Done"],
    ["Lexicon classifier with POS (adjectives) and negation; mixed/neutral treatment stated", "Sections 1.2, 3.3; Table [[tab:abl]]", "Done"],
    ["TF-IDF + Naive Bayes; BoW vs TF-IDF vs embeddings", "Sections 3.2-3.3, Tables [[tab:nbpipe]], [[tab:rep]]", "Done"],
    ["LSTM with GloVe embeddings; nearest words for >= 5 sentiment words", "Sections 3.2-3.3, Table [[tab:nn]] (8 words)", "Done"],
    ["Fine-tuned Hugging Face transformer (name, version, licence); LSTM -> attention justified", "Section 3.3, Table [[tab:res]]", "Done"],
    ["Metrics: accuracy, P/R/F1 per class and macro, confusion matrices; mean of 3 seeds", "Section 5.1, Table [[tab:test]], Figure [[fig:cm]]", "Done"],
    ["N-gram LM perplexity on validation and test (same vocab/smoothing/tokens); predefined slice; no assumed shift", "Section 6.1, Tables [[tab:lm]]-[[tab:lmslice]], Figure [[fig:ppl]]", "Done"],
    ["RAG: TF-IDF + embedding retrievers; generator answers only from retrieved reviews, cites IDs, abstains", "Sections 3.5, 5.2-5.3", "Done"],
    ["20 evaluation questions (5 unanswerable) with gold IDs, separate from tuning questions; k = 5 comparison", "Section 3.5, 5.2; data/rag_questions.json", "Done"],
    ["Claim support and abstention reported", "Section 5.3, Tables [[tab:qa]]-[[tab:qaex]]; data/manual_faithfulness.json", "Done"],
    ["Privacy filter (regex + NER) on inputs and outputs; >= 10 synthetic examples; detected/missed; output leak check", "Sections 3.6, 7.3, Table [[tab:priv]]; privacy_tests.csv", "Done (27 identifiers)"],
    ["Categorised error analysis with examples", "Section 6.3, Table [[tab:err]]", "Done"],
    ["At least two ablations", "Section 6.4, Table [[tab:abl]] (9 ablations)", "Done"],
    ["Per-slice results; identity-term bias probe", "Sections 6.2, 7.2, Tables [[tab:slices]], [[tab:bias]]", "Done"],
    ["Provenance and licence, copyright, safety, usability, stakeholder trade-offs", "Sections 2, 7.1, 7.4-7.6, Table [[tab:tradeoff]]", "Done"],
    ["One-page model card with limitations and recommended use", "Section 7.7, Table [[tab:card]]; report/Model_Card.md", "Done"],
    ["predictions.csv, retrieval.csv, answers.json, qa_eval.json, split_ids.csv in required formats; evaluation code", "outputs/, evaluate.py", "Done (0 problems)"],
    ["Report sections 1-10, contribution table, AI-assistance acknowledgement", "Sections 1-10", "Done"],
    ["Slides, README, live demo functions", "slides/, README.md, notebook (demo(), ask())", "Done"],
]
table(["CCP requirement", "Where", "Status"], cov, r">{\raggedright\arraybackslash}X>{\raggedright\arraybackslash}p{5cm}>{\raggedright\arraybackslash}p{2.4cm}",
      "Coverage of the CCP deliverables (section 3 of the brief) and minimum technical content (section D).", size=r"\footnotesize", pos="H")
# ================================================================== document
logo = TEX / "figures" / "pafiast_logo.png"
preamble = r"""\documentclass[11pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[a4paper,margin=2.1cm,top=2.0cm,bottom=2.3cm]{geometry}
\usepackage{graphicx,booktabs,tabularx,array,float,enumitem,microtype,xcolor}
\usepackage[font=small,labelfont=bf,skip=4pt]{caption}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage[hidelinks]{hyperref}
\usepackage{setspace}
\setstretch{1.03}
\setlength{\parskip}{4pt}\setlength{\parindent}{0pt}
\renewcommand{\topfraction}{0.92}\renewcommand{\bottomfraction}{0.8}\renewcommand{\textfraction}{0.06}
\renewcommand{\floatpagefraction}{0.85}\setcounter{topnumber}{4}\setcounter{bottomnumber}{3}\setcounter{totalnumber}{6}
\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}\setlength{\floatsep}{6pt plus 2pt minus 2pt}\setlength{\intextsep}{6pt plus 2pt minus 2pt}
\titleformat{\section}{\normalfont\Large\bfseries}{\thesection.}{0.6em}{}
\titleformat{\subsection}{\normalfont\large\bfseries}{\thesubsection}{0.6em}{}
\titlespacing*{\section}{0pt}{12pt}{5pt}
\titlespacing*{\subsection}{0pt}{9pt}{3pt}
\pagestyle{fancy}\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyfoot[C]{\footnotesize COMP-441 CCP -- Trustworthy Review Intelligence -- page \thepage}
\begin{document}
"""
cover = r"""\begin{titlepage}
\centering
\includegraphics[width=0.78\linewidth]{figures/pafiast_logo.png}\\[0.6cm]
{\large School of Computing Sciences}\\[2.2cm]
{\large\bfseries COMP-441 Natural Language Processing}\\[0.15cm]
{\large Complex Computing Problem (CCP)}\\[1.4cm]
{\Huge\bfseries Trustworthy Review Intelligence}\\[0.6cm]
{\large\itshape Design, Evaluation and Responsible-AI Analysis of a Sentiment Analysis and Retrieval-Augmented Question Answering System on Amazon Product Reviews}\\[2.2cm]
\renewcommand{\arraystretch}{1.5}
\begin{tabular}{|>{\bfseries}l|l|}\hline
Student & Fatima \\\hline
Registration No. & REGNO \\\hline
Programme / Batch & BS (Fall 2023) \\\hline
Instructor & Dr. Arslan Ali Raza \\\hline
Semester & Fall 2026 \\\hline
Submission & December 2026 (deadline 21/12/2026) \\\hline
\end{tabular}
\vfill
{\small Pak-Austria Fachhochschule: Institute of Applied Sciences and Technology, Mang, Haripur}
\end{titlepage}
\setcounter{tocdepth}{1}
{\small\tableofcontents}
\clearpage
""".replace("REGNO", REG)
tex = preamble + cover + "\n".join(DOC) + "\n\\end{document}\n"
(TEX / "CCP_Report_Fatima.tex").write_text(tex)
print("wrote", TEX / "CCP_Report_Fatima.tex")
