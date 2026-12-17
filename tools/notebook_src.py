# %% [markdown]
# # Trustworthy Review Intelligence
# ## COMP-441 Natural Language Processing - Complex Computing Problem (CCP)
#
# **Sentiment analysis + retrieval-augmented question answering + responsible-AI audit on Amazon product reviews**
#
# | | |
# |---|---|
# | Student | Fatima (Reg. No. `B23F0001CS038`) |
# | Programme | BS (Fall 2023), PAF-IAST, School of Computing Sciences |
# | Instructor | Dr. Arslan Ali Raza |
# | Corpus | Amazon Review Polarity (Zhang et al., 2015) - reproducible 4,000-review subset |
#
# This notebook runs **end-to-end** with fixed seeds (`42`, and `42/43/44` for neural models) on a single CPU machine in
# well under 60 minutes. Every number in the report is produced here and written to `outputs/`.
# `evaluate.py` recomputes the headline metrics from the submitted output files only.
#
# **Sections**
# 1. Setup and reproducibility
# 2. Data, provenance and stratified splits
# 3. Preprocessing pipeline
# 4. Representations (BoW, TF-IDF, GloVe) and TF-IDF + Naive Bayes
# 5. Lexicon-based classifier (POS + negation)
# 6. BiLSTM with GloVe embeddings (3 seeds)
# 7. Fine-tuned transformer - ELECTRA-small (3 seeds)
# 8. Held-out test evaluation of all four classifiers
# 9. N-gram language model, perplexity and shift analysis
# 10. Slice analysis and categorised error analysis
# 11. Privacy filter (regex + NER)
# 12. RAG question answering with citations and abstention
# 13. Identity-term bias probe
# 14. Ablation summary, run log and export

# %% [markdown]
# ## 1. Setup and reproducibility

# %%
import json, os, sys, time, platform, warnings, random
from pathlib import Path
warnings.filterwarnings("ignore")
T_START = time.time()
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, sklearn, nltk, spacy, transformers
from IPython.display import display, Image

from src import config as C
from src.config import set_seed
set_seed(C.SEED)
if C.TORCH_THREADS:
    torch.set_num_threads(C.TORCH_THREADS)
from src.preprocess import ensure_nltk
ensure_nltk()

pd.set_option("display.width", 160); pd.set_option("display.max_colwidth", 120)
RESULTS = {}            # every reported number is collected here -> outputs/results.json
TIMINGS = {}
def tick(name, t0): TIMINGS[name] = round(time.time() - t0, 1); print(f"[time] {name}: {TIMINGS[name]} s")

ENV = {"python": platform.python_version(), "platform": platform.platform(), "cpu_threads": torch.get_num_threads(),
       "cuda": torch.cuda.is_available(), "numpy": np.__version__, "pandas": pd.__version__,
       "scikit-learn": sklearn.__version__, "nltk": nltk.__version__, "spacy": spacy.__version__,
       "torch": torch.__version__, "transformers": transformers.__version__}
RESULTS["environment"] = ENV
print(json.dumps(ENV, indent=1))

# %% [markdown]
# ## 2. Data, provenance and stratified splits
#
# * **Corpus:** Amazon Review Polarity (`fancyzhx/amazon_polarity` on the Hugging Face hub), built by Zhang, Zhao & LeCun (2015)
#   from the SNAP Amazon reviews of McAuley & Leskovec (2013). Reviews span ~18 years up to March 2013.
# * **Labels:** 1-2 stars -> `negative`, 4-5 stars -> `positive`; 3-star (neutral) reviews were removed by the dataset authors.
# * **Licence:** the hub card lists Apache-2.0 for the dataset packaging; the review texts remain the authors'/Amazon's content,
#   so we redistribute **only review IDs**, not text (see report section 7).
# * **Sampling:** from the original 400,000-review *test* split we remove exact/near-exact duplicates (case and punctuation
#   insensitive), then draw a **stratified 4,000-review sample with seed 42**, then split **80:10:10 (stratified, seed 42)**.
#   Review IDs encode the source row (`amzpol_test_<row>`) so the subset can be rebuilt from the public file.

# %%
t0 = time.time()
from src import data as D
raw, prov = D.load_raw()
corpus, dstats = D.build_corpus(raw)
corpus = D.stratified_split(corpus)
counts = D.check_splits(corpus)
prov.update(dstats); prov["fingerprint"] = D.fingerprint(corpus)
RESULTS["data"] = {"provenance": prov, "class_counts": counts.to_dict()}
print(json.dumps(prov, indent=1)); display(counts)

corpus[["review_id", "split"]].to_csv(C.OUT_DIR / "split_ids.csv", index=False)
train = corpus[corpus.split == "train"].reset_index(drop=True)
val = corpus[corpus.split == "validation"].reset_index(drop=True)
test = corpus[corpus.split == "test"].reset_index(drop=True)
y_tr, y_va, y_te = train.label.values, val.label.values, test.label.values
lens = corpus.text.str.split().str.len()
RESULTS["data"]["length_words"] = lens.describe().round(1).to_dict()
print("review length (words):", lens.describe().round(1).to_dict())
tick("data", t0)

# %% [markdown]
# ## 3. Preprocessing pipeline
#
# | Step | Choice | Why |
# |---|---|---|
# | Normalisation | HTML unescape, strip tags, lower-case, squeeze elongations (`soooo`->`soo`), collapse `!!!` | reviews are noisy, informal text |
# | Regular expressions | URL / e-mail / money / number -> placeholder tokens | rare surface forms carry no sentiment; also keeps identifiers out of features |
# | Tokenisation | NLTK sentence splitter + Treebank tokenizer | splits `don't` -> `do` + `n't`, making negation an explicit token |
# | Negation marking | `NEG_` prefix up to the next punctuation | lets a bag-of-words model distinguish `good` from `not good` |
# | Stemming vs lemmatisation | Porter stemmer vs WordNet lemmatiser with POS tags | compared on validation data (ablation below) |
# | Stop words | NLTK list **minus negations and contrast words** | "not", "but", "very" carry sentiment |
#
# Different models need different inputs: NB uses the full pipeline; the LSTM uses lower-cased, un-stemmed tokens (GloVe
# vectors exist for surface forms, not stems); the transformer uses near-raw text (its WordPiece tokenizer handles case
# and morphology).

# %%
from src import preprocess as P
example = "I DON'T think it's worth $49.99!!! The battery died sooooo fast... see www.example.com - Not happy, but the case is lovely."
demo = {name: P.preprocess(example, **cfg) for name, cfg in P.PIPELINES.items()}
for name, toks in demo.items():
    print(f"{name:38s} {toks}")

# %% [markdown]
# **Where stemming vs lemmatisation changes the result.** Porter stemming conflates words that differ in sentiment or
# meaning, while the POS-aware lemmatiser keeps them apart (and maps comparatives to their base form):

# %%
pairs = ["disappointing", "disappointed", "disappointment", "worse", "worst", "better", "terribly", "terrific", "excellently", "universal", "university"]
st_vs_lem = pd.DataFrame({"word": pairs,
                          "porter_stem": [P._stem_word(w) for w in pairs],
                          "wordnet_lemma(adj/adv/noun)": [P._lem.lemmatize(w, "a") if w in ("worse","worst","better") else P._lem.lemmatize(w) for w in pairs]})
display(st_vs_lem)
RESULTS["stem_vs_lemma_words"] = st_vs_lem.to_dict(orient="records")

# %%
t0 = time.time()
TOK = {}   # cache: pipeline name -> {split: token lists}
for name, cfg in P.PIPELINES.items():
    TOK[name] = {s: P.run_pipeline(df.text, **cfg) for s, df in (("train", train), ("val", val), ("test", test))}
# token streams for LSTM / n-gram LM: lower-cased Treebank tokens, no stemming, no placeholders, punctuation kept
def lm_tokens(texts): return [P.tokenize(P.normalize(t, placeholders=False)) for t in texts]
LMTOK = {s: lm_tokens(df.text) for s, df in (("train", train), ("val", val), ("test", test))}
tick("preprocessing", t0)

# %% [markdown]
# ## 4. Representations and TF-IDF + Naive Bayes
# ### 4.1 Preprocessing ablation and BoW vs TF-IDF (validation set)
# Every configuration is tuned (n-gram range, `min_df`, Laplace `alpha`) on the **validation** split only.

# %%
t0 = time.time()
from src import classical as CL
from sklearn.metrics import f1_score, accuracy_score
abl_rows, best_overall = [], None
for name in P.PIPELINES:
    for rep in ("bow", "tfidf"):
        cfg, f1, _ = CL.tune_nb(TOK[name]["train"], y_tr, TOK[name]["val"], y_va, rep=rep)
        abl_rows.append({"pipeline": name, "representation": rep, "best_config": str(cfg), "val_macro_f1": round(f1, 4)})
        if rep == "tfidf" and (best_overall is None or f1 > best_overall[2] + 1e-9):
            best_overall = (name, cfg, f1)
nb_ablation = pd.DataFrame(abl_rows)
display(nb_ablation.pivot(index="pipeline", columns="representation", values="val_macro_f1").loc[list(P.PIPELINES)])
nb_ablation.to_csv(C.TAB_DIR / "ablation_preprocessing_nb.csv", index=False)
NB_PIPE, NB_CFG, NB_VAL = best_overall
print("selected TF-IDF+NB pipeline:", NB_PIPE, NB_CFG, "val macro-F1", round(NB_VAL, 4))
RESULTS["nb"] = {"selected_pipeline": NB_PIPE, "selected_config": {k: str(v) for k, v in NB_CFG.items()}, "val_macro_f1": NB_VAL,
                 "ablation": abl_rows}
tick("nb_tuning", t0)

# %%
nb_model = CL.make_nb(rep="tfidf", **NB_CFG).fit(TOK[NB_PIPE]["train"], y_tr)
nb_val_pred = nb_model.predict(TOK[NB_PIPE]["val"])
nb_test_pred = nb_model.predict(TOK[NB_PIPE]["test"])
nb_test_prob = nb_model.predict_proba(TOK[NB_PIPE]["test"])[:, 1]
feats = CL.top_features(nb_model, 15)
print("most negative features:", feats["negative"]); print("most positive features:", feats["positive"])
RESULTS["nb"]["top_features"] = feats
RESULTS["nb"]["vocab_size"] = len(nb_model.named_steps["vec"].vocabulary_)

# %% [markdown]
# **Example where the morphology choice changes a prediction.** We look for validation reviews on which the best stemmed and
# best lemmatised NB models (same tuning procedure) disagree, and show the tokens responsible.

# %%
def fit_cfg(pipe):
    row = nb_ablation[(nb_ablation.pipeline == pipe) & (nb_ablation.representation == "tfidf")].iloc[0]
    cfg = eval(row.best_config)
    return CL.make_nb(rep="tfidf", **cfg).fit(TOK[pipe]["train"], y_tr)
m_stem, m_lem = fit_cfg("+stemming"), fit_cfg("+lemmatisation")
p_stem, p_lem = m_stem.predict(TOK["+stemming"]["val"]), m_lem.predict(TOK["+lemmatisation"]["val"])
diff_idx = np.where(p_stem != p_lem)[0]
print(f"stemmed vs lemmatised NB disagree on {len(diff_idx)} of {len(val)} validation reviews; "
      f"stem correct on {int((p_stem[diff_idx]==y_va[diff_idx]).sum())}, lemma correct on {int((p_lem[diff_idx]==y_va[diff_idx]).sum())}")
ex_rows = []
for i in diff_idx[:4]:
    st, lm = TOK["+stemming"]["val"][i], TOK["+lemmatisation"]["val"][i]
    changed = [(a, b) for a, b in zip(lm, st) if a != b and a.replace("NEG_", "")[:4] == b.replace("NEG_", "")[:4]][:6]
    ex_rows.append({"review_id": val.review_id[i], "gold": C.LABEL_NAMES[y_va[i]], "stem_pred": C.LABEL_NAMES[p_stem[i]],
                    "lemma_pred": C.LABEL_NAMES[p_lem[i]], "lemma->stem token changes": changed, "text": val.text[i][:160]})
stem_lemma_examples = pd.DataFrame(ex_rows); display(stem_lemma_examples)
RESULTS["stem_vs_lemma"] = {"n_disagree": int(len(diff_idx)), "stem_correct": int((p_stem[diff_idx]==y_va[diff_idx]).sum()),
                            "lemma_correct": int((p_lem[diff_idx]==y_va[diff_idx]).sum()), "examples": ex_rows}

# %% [markdown]
# ### 4.2 GloVe word embeddings and nearest neighbours
# Pre-trained GloVe 6B-300d vectors are loaded once; they initialise the LSTM and power the embedding retriever.

# %%
t0 = time.time()
from src.embeddings import load_glove, embedding_matrix
needed = {t for split in LMTOK.values() for toks in split for t in toks}
glove = load_glove(needed)
sent_words = ["excellent", "terrible", "disappointed", "love", "awful", "refund", "broke", "recommend"]
nn_rows = [{"word": w, "nearest neighbours (cosine)": ", ".join(f"{n} ({s:.2f})" for n, s in glove.nearest(w, 8))} for w in sent_words]
display(pd.DataFrame(nn_rows))
cov = np.mean([t in glove for toks in LMTOK["train"] for t in toks])
print(f"GloVe token coverage on training text: {cov:.3%}  (vectors kept: {len(glove.words):,})")
RESULTS["glove"] = {"nearest": nn_rows, "token_coverage_train": cov}
tick("glove", t0)

# %% [markdown]
# ### 4.3 Representation comparison: BoW vs TF-IDF vs mean GloVe embedding
# Same training data, each representation with its natural linear classifier, tuned on validation.

# %%
rep_rows = []
for rep in ("bow", "tfidf"):
    row = nb_ablation[(nb_ablation.pipeline == NB_PIPE) & (nb_ablation.representation == rep)].iloc[0]
    m = CL.make_nb(rep=rep, **eval(row.best_config)).fit(TOK[NB_PIPE]["train"], y_tr)
    rep_rows.append({"representation": rep.upper() + " + MultinomialNB", "val_macro_f1": f1_score(y_va, m.predict(TOK[NB_PIPE]["val"]), average="macro")})
emb_tr = CL.mean_embedding([[t for t in x if t.isalpha()] for x in LMTOK["train"]], glove)
emb_va = CL.mean_embedding([[t for t in x if t.isalpha()] for x in LMTOK["val"]], glove)
lr_emb, c_best, f1_emb = CL.embedding_logreg(emb_tr, y_tr, emb_va, y_va, seed=C.SEED)
rep_rows.append({"representation": f"mean GloVe-300d + LogisticRegression (C={c_best})", "val_macro_f1": f1_emb})
rep_cmp = pd.DataFrame(rep_rows).round(4); display(rep_cmp)
RESULTS["representation_comparison"] = rep_cmp.to_dict(orient="records")

# %% [markdown]
# ## 5. Lexicon-based classifier (POS tags + negation)
# Configured on validation data only (grid over POS weights, negation window and contrast weighting; threshold `theta`).

# %%
t0 = time.time()
from src.lexicon import LexiconClassifier
lex = LexiconClassifier()
grid = dict(w_adj=[1.0, 1.5, 2.0], w_noun=[0.5, 1.0], neg_window=[2, 3, 4], w_after_but=[1.0, 1.5, 2.0])
tune = lex.tune(val.text, y_va, grid)
print("best lexicon configuration (validation):", tune["best"], "macro-F1", round(tune["val_macro_f1"], 4))
lex_test_score = lex.scores(test.text); lex_test_pred = (lex_test_score > lex.params["theta"]).astype(int)
lex_val_pred = lex.predict(val.text)
mixed = np.abs(lex_test_score) <= lex.params["neutral_band"]
no_hit = np.array([len(lex.score_one(t, explain=True)[1]) == 0 for t in test.text])
print(f"test reviews flagged mixed/neutral by the lexicon: {mixed.mean():.1%} (no lexicon word at all: {no_hit.mean():.1%}); "
      f"accuracy on them {accuracy_score(y_te[mixed], lex_test_pred[mixed]) if mixed.any() else float('nan'):.3f} vs "
      f"{accuracy_score(y_te[~mixed], lex_test_pred[~mixed]):.3f} on the rest")
for s in ["This is not a good product.", "Not bad at all, actually quite nice.", "The screen is great but the battery is terrible.",
          "I was hoping to love it.", "Absolutely terrible, do not buy!"]:
    sc, tr = lex.score_one(s, explain=True); print(f"{sc:+.3f}  {s}  -> {tr}")
RESULTS["lexicon"] = {"best": tune["best"], "val_macro_f1": tune["val_macro_f1"], "test_mixed_fraction": float(mixed.mean()),
                      "test_no_lexicon_word_fraction": float(no_hit.mean()),
                      "acc_mixed": float(accuracy_score(y_te[mixed], lex_test_pred[mixed])) if mixed.any() else None,
                      "acc_rest": float(accuracy_score(y_te[~mixed], lex_test_pred[~mixed]))}
tick("lexicon", t0)

# %% [markdown]
# **Lexicon ablation (validation):** what do POS weighting, negation handling and contrast weighting each contribute?

# %%
best = dict(lex.params)
lex_abl = []
for label, change in [("full model", {}), ("- POS weighting", {"use_pos": False}), ("- negation handling", {"use_negation": False}),
                      ("- contrast weighting", {"use_contrast": False}), ("- all three (plain lexicon sum)", {"use_pos": False, "use_negation": False, "use_contrast": False})]:
    lex.params.update(best); lex.params.update(change)
    lex_abl.append({"variant": label, "val_macro_f1": f1_score(y_va, lex.predict(val.text), average="macro"),
                    "test_macro_f1": f1_score(y_te, lex.predict(test.text), average="macro")})
lex.params.update(best)
lex_abl = pd.DataFrame(lex_abl).round(4); display(lex_abl)
lex_abl.to_csv(C.TAB_DIR / "ablation_lexicon.csv", index=False)
RESULTS["lexicon"]["ablation"] = lex_abl.to_dict(orient="records")

# %% [markdown]
# ## 6. BiLSTM with GloVe embeddings
# Vocabulary from training tokens (min frequency 2); sequences truncated to 200 tokens; BiLSTM 96 units per direction;
# 3 seeds; at most 5 epochs with early stopping (patience 1) on validation macro-F1. **Ablation:** the same network with randomly initialised embeddings (3 seeds).

# %%
t0 = time.time()
from src import lstm as L
itos = L.build_vocab(LMTOK["train"], C.LSTM_CFG["min_freq"]); stoi = {w: i for i, w in enumerate(itos)}
enc = {s: L.encode(LMTOK[s], stoi, C.LSTM_CFG["max_len"]) for s in ("train", "val", "test")}
trunc = np.mean([len(t) > C.LSTM_CFG["max_len"] for t in LMTOK["train"]])
print(f"LSTM vocabulary {len(itos):,} types; {trunc:.1%} of training reviews truncated at {C.LSTM_CFG['max_len']} tokens")
LSTM_RUNS, LSTM_HIST = {}, []
for init in ("glove", "random"):
    for seed in C.NEURAL_SEEDS:
        emb, cov = embedding_matrix(glove, itos, seed) if init == "glove" else (None, 0)
        print(f"BiLSTM ({init} init) seed {seed}" + (f" - GloVe covers {cov:.1%} of vocab" if init == "glove" else ""))
        model, hist = L.train_lstm(enc["train"], enc["val"], y_tr, y_va, itos, emb, seed)
        LSTM_HIST += [{**h, "init": init} for h in hist]
        LSTM_RUNS[(init, seed)] = {"val_prob": L.predict_proba(model, *enc["val"]), "test_prob": L.predict_proba(model, *enc["test"])}
        if init == "glove" and seed == C.SEED:
            lstm_main = model
pd.DataFrame(LSTM_HIST).to_csv(C.TAB_DIR / "lstm_training_log.csv", index=False)
RESULTS["lstm"] = {"vocab": len(itos), "truncated_fraction": float(trunc), "glove_vocab_coverage": float(embedding_matrix(glove, itos, 0)[1])}
tick("lstm", t0)

# %% [markdown]
# ## 7. Fine-tuned transformer: ELECTRA-small
# `google/electra-small-discriminator` (Apache-2.0, 14M parameters) fine-tuned for 2 epochs (lr 2e-4, batch 32, length-bucketed
# batches), 3 seeds, max 128 WordPiece tokens,
# best epoch selected on validation macro-F1. It is the attention-based successor of the LSTM: self-attention connects every
# token pair directly, so long-range cues ("... but overall I returned it") do not have to survive a recurrent bottleneck.

# %%
t0 = time.time()
from src import transformer_clf as T
tok = T.load_tokenizer()
lens_wp = [len(x) for x in tok(list(train.text), truncation=False)["input_ids"]]
print(f"WordPiece length: median {np.median(lens_wp):.0f}, 95th pct {np.percentile(lens_wp, 95):.0f}; "
      f"{np.mean(np.array(lens_wp) > C.TRANSFORMER_CFG['max_len']):.1%} of training reviews truncated")
tenc = {s: T.tokenize(tok, df.text, C.TRANSFORMER_CFG["max_len"]) for s, df in (("train", train), ("val", val), ("test", test))}
TR_RUNS, TR_HIST = {}, []
for seed in C.NEURAL_SEEDS:
    print(f"ELECTRA-small seed {seed}")
    model, hist = T.finetune(tenc["train"], tenc["val"], y_tr, y_va, seed)
    TR_HIST += hist
    TR_RUNS[seed] = {"val_prob": T.predict_proba(model, *tenc["val"]), "test_prob": T.predict_proba(model, *tenc["test"])}
    if seed == C.SEED:
        electra_main = model
    else:
        del model
pd.DataFrame(TR_HIST).to_csv(C.TAB_DIR / "transformer_training_log.csv", index=False)
RESULTS["transformer"] = {"name": C.TRANSFORMER_NAME, "truncated_fraction": float(np.mean(np.array(lens_wp) > C.TRANSFORMER_CFG["max_len"])),
                          "cfg": C.TRANSFORMER_CFG}
tick("transformer", t0)

# %% [markdown]
# ## 8. Held-out test evaluation of all four classifiers
# The test split is used here for the first time. `predictions.csv` holds one row per (test review, model, seed).

# %%
from src import evaluation as E
lab = np.vectorize(C.LABEL_NAMES.get)
rows = []
def add(model, seed, pred):
    rows.append(pd.DataFrame({"review_id": test.review_id, "model": model, "seed": seed,
                              "true_label": lab(y_te), "predicted_label": lab(np.asarray(pred).astype(int))}))
add("lexicon_pos_negation", C.SEED, lex_test_pred)
add("tfidf_naive_bayes", C.SEED, nb_test_pred)
for seed in C.NEURAL_SEEDS:
    add("bilstm_glove", seed, LSTM_RUNS[("glove", seed)]["test_prob"] > 0.5)
for seed in C.NEURAL_SEEDS:
    add("electra_small_finetuned", seed, TR_RUNS[seed]["test_prob"] > 0.5)
predictions = pd.concat(rows, ignore_index=True)
predictions.to_csv(C.OUT_DIR / "predictions.csv", index=False)
MAIN_MODELS = ["lexicon_pos_negation", "tfidf_naive_bayes", "bilstm_glove", "electra_small_finetuned"]

per_seed, agg = E.summarise(predictions)
cols = ["accuracy", "precision_negative", "recall_negative", "f1_negative", "precision_positive", "recall_positive", "f1_positive",
        "macro_precision", "macro_recall", "macro_f1"]
test_table = (agg.xs("mean", axis=1, level=1)[cols] * 100).round(2).loc[MAIN_MODELS]
test_std = (agg.xs("std", axis=1, level=1)[["accuracy", "macro_f1"]] * 100).round(2).loc[MAIN_MODELS].fillna(0)
test_table["macro_f1_std"] = test_std["macro_f1"]; test_table["accuracy_std"] = test_std["accuracy"]
display(test_table)
test_table.to_csv(C.TAB_DIR / "test_metrics.csv")
per_seed.to_csv(C.TAB_DIR / "test_metrics_per_seed.csv", index=False)
RESULTS["test_metrics"] = test_table.to_dict(orient="index")
RESULTS["test_metrics_per_seed"] = per_seed.round(5).to_dict(orient="records")

# validation metrics of the same models (selection happened here)
val_rows = {"lexicon_pos_negation": [f1_score(y_va, lex_val_pred, average="macro")],
            "tfidf_naive_bayes": [f1_score(y_va, nb_val_pred, average="macro")],
            "bilstm_glove": [f1_score(y_va, LSTM_RUNS[("glove", s)]["val_prob"] > .5, average="macro") for s in C.NEURAL_SEEDS],
            "electra_small_finetuned": [f1_score(y_va, TR_RUNS[s]["val_prob"] > .5, average="macro") for s in C.NEURAL_SEEDS]}
val_table = pd.DataFrame({m: {"val_macro_f1_mean": 100*np.mean(v), "val_macro_f1_std": 100*np.std(v, ddof=1) if len(v) > 1 else 0,
                              "test_macro_f1_mean": test_table.loc[m, "macro_f1"]} for m, v in val_rows.items()}).T.round(2)
display(val_table)
RESULTS["val_vs_test"] = val_table.to_dict(orient="index")

E.plot_confusions(predictions, MAIN_MODELS, C.FIG_DIR / "confusion_matrices.png")
display(Image(str(C.FIG_DIR / "confusion_matrices.png")))

# %% [markdown]
# **LSTM embedding ablation (GloVe vs random initialisation), test set, mean of 3 seeds**

# %%
emb_abl = []
for init in ("glove", "random"):
    f1s = [f1_score(y_te, LSTM_RUNS[(init, s)]["test_prob"] > .5, average="macro") for s in C.NEURAL_SEEDS]
    v1s = [f1_score(y_va, LSTM_RUNS[(init, s)]["val_prob"] > .5, average="macro") for s in C.NEURAL_SEEDS]
    emb_abl.append({"embedding init": init, "val_macro_f1": 100*np.mean(v1s), "test_macro_f1": 100*np.mean(f1s), "test_std": 100*np.std(f1s, ddof=1)})
emb_abl = pd.DataFrame(emb_abl).round(2); display(emb_abl)
RESULTS["ablation_lstm_embeddings"] = emb_abl.to_dict(orient="records")

# %% [markdown]
# **Cost / interpretability profile** (training time measured in this run, inference time per 1,000 reviews on this machine).

# %%
def time_inference(fn, texts, n=400):
    t = time.time(); fn(list(texts[:n])); return (time.time() - t) / n * 1000
inf = {"lexicon_pos_negation": time_inference(lambda x: [LexiconClassifier.score_one(lex, s) for s in x], val.text + " ") ,
       "tfidf_naive_bayes": time_inference(lambda x: nb_model.predict(P.run_pipeline(x, **P.PIPELINES[NB_PIPE])), val.text),
       "bilstm_glove": time_inference(lambda x: L.predict_proba(lstm_main, *L.encode(lm_tokens(x), stoi, C.LSTM_CFG["max_len"])), val.text),
       "electra_small_finetuned": time_inference(lambda x: T.predict_texts(electra_main, tok, x), val.text)}
cost = pd.DataFrame({"training + tuning time_s (all seeds)": {"lexicon_pos_negation": TIMINGS["lexicon"], "tfidf_naive_bayes": TIMINGS["nb_tuning"],
                                                  "bilstm_glove": TIMINGS["lstm"] / 2, "electra_small_finetuned": TIMINGS["transformer"]},
                     "inference_s_per_1000_reviews": inf,
                     "parameters": {"lexicon_pos_negation": f"{len(lex.lex):,} lexicon entries + 11 rules",
                                    "tfidf_naive_bayes": f"{2*RESULTS['nb']['vocab_size']:,}",
                                    "bilstm_glove": f"{sum(p.numel() for p in lstm_main.parameters()):,}",
                                    "electra_small_finetuned": f"{sum(p.numel() for p in electra_main.parameters()):,}"},
                     "interpretability": {"lexicon_pos_negation": "high - every word's contribution is listed",
                                          "tfidf_naive_bayes": "high - per-feature log-odds", "bilstm_glove": "low",
                                          "electra_small_finetuned": "low (attention maps are not explanations)"}})
cost["test_macro_f1"] = test_table["macro_f1"]
display(cost)
RESULTS["cost"] = cost.astype(str).to_dict(orient="index")

# %% [markdown]
# ## 9. N-gram language model, perplexity and shift analysis
# A trigram model with interpolated Kneser-Ney smoothing (discount 0.75) is trained on **training** text only. Validation and
# test text use the *same* vocabulary (training words with count >= 2, others -> `<unk>`), smoothing and tokenisation.
# We do **not** assume that a shift exists: we test for it (bootstrap CI on the mean per-review log-perplexity, OOV rates)
# and then relate perplexity to classification errors.

# %%
t0 = time.time()
from src.ngram import KneserNeyLM, bootstrap_diff
lm_rows = []
for order in (2, 3):
    lm = KneserNeyLM(order=order, min_freq=C.NGRAM_CFG["min_freq"], discount=C.NGRAM_CFG["discount"]).fit(LMTOK["train"])
    lm_rows.append({"model": f"{order}-gram KN", "train_ppl": lm.perplexity(LMTOK["train"]), "val_ppl": lm.perplexity(LMTOK["val"]),
                    "test_ppl": lm.perplexity(LMTOK["test"]), "val_oov": lm.oov_rate(LMTOK["val"]), "test_oov": lm.oov_rate(LMTOK["test"])})
lm = KneserNeyLM(order=3, min_freq=C.NGRAM_CFG["min_freq"], discount=C.NGRAM_CFG["discount"]).fit(LMTOK["train"])
print("normalisation check: sum_w P(w | 'the', 'product') =", round(lm.check_normalised(), 4))
lm_table = pd.DataFrame(lm_rows).round(4); display(lm_table)
ppl_val, ppl_test = lm.per_doc_perplexity(LMTOK["val"]), lm.per_doc_perplexity(LMTOK["test"])
diff, ci = bootstrap_diff(ppl_test, ppl_val)
print(f"mean log-perplexity test - val = {diff:+.4f}, 95% bootstrap CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
from scipy.stats import mannwhitneyu, ks_2samp
mw = mannwhitneyu(ppl_val, ppl_test); ks = ks_2samp(ppl_val, ppl_test)
print(f"Mann-Whitney U p = {mw.pvalue:.3f}; Kolmogorov-Smirnov p = {ks.pvalue:.3f}")
RESULTS["ngram"] = {"table": lm_table.to_dict(orient="records"), "logppl_diff_test_minus_val": diff, "ci95": ci,
                    "mannwhitney_p": float(mw.pvalue), "ks_p": float(ks.pvalue)}

# %% [markdown]
# **Predefined slice:** reviews that contain a negation word, compared with the whole test set. We also compare short vs long
# reviews and relate per-review perplexity (quartiles) to each classifier's accuracy.

# %%
LEN_T = int(train.text.str.split().str.len().median())          # median length from TRAINING data
test_s = E.add_slices(test, LEN_T); val_s = E.add_slices(val, LEN_T)
test_s["ppl"] = ppl_test; val_s["ppl"] = ppl_val
slice_ppl = []
for name, d in [("validation (all)", val_s), ("test (all)", test_s)] + \
               [(f"test: {v}", test_s[test_s.slice_negation == v]) for v in ("has negation", "no negation")] + \
               [(f"test: {v}", test_s[test_s.slice_length == v]) for v in ("short", "long")]:
    idx = d.index
    toks = [LMTOK["test" if name.startswith("test") else "val"][i] for i in idx]
    slice_ppl.append({"subset": name, "n": len(d), "corpus_perplexity": lm.perplexity(toks),
                      "median_review_ppl": float(np.median(d.ppl)), "oov_rate": lm.oov_rate(toks)})
slice_ppl = pd.DataFrame(slice_ppl).round(3); display(slice_ppl)
RESULTS["ngram"]["slices"] = slice_ppl.to_dict(orient="records")

pred_wide = {m: predictions[predictions.model == m].groupby("review_id").apply(
                 lambda g: (g.predicted_label == g.true_label).mean()).reindex(test.review_id).values for m in MAIN_MODELS}
test_s["ppl_quartile"] = pd.qcut(test_s.ppl, 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
q_rows = []
for q, d in test_s.groupby("ppl_quartile", observed=True):
    r = {"perplexity quartile": q, "n": len(d), "ppl range": f"{d.ppl.min():.0f}-{d.ppl.max():.0f}", "mean words": round(d.n_words.mean(), 1)}
    for m in MAIN_MODELS:
        r[m] = round(100 * pred_wide[m][d.index].mean(), 1)
    q_rows.append(r)
ppl_q = pd.DataFrame(q_rows); display(ppl_q)
from scipy.stats import spearmanr
corr = {m: spearmanr(ppl_test, pred_wide[m]) for m in MAIN_MODELS}
for m, c in corr.items(): print(f"Spearman(perplexity, per-review accuracy) {m}: rho={c.correlation:+.3f} p={c.pvalue:.3f}")
RESULTS["ngram"]["quartiles"] = ppl_q.astype(str).to_dict(orient="records")
RESULTS["ngram"]["spearman"] = {m: {"rho": float(c.correlation), "p": float(c.pvalue)} for m, c in corr.items()}

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
bins = np.logspace(np.log10(min(ppl_val.min(), ppl_test.min())), np.log10(np.percentile(np.r_[ppl_val, ppl_test], 99.5)), 40)
ax[0].hist(ppl_val, bins=bins, alpha=.6, label=f"validation (median {np.median(ppl_val):.0f})", density=True)
ax[0].hist(ppl_test, bins=bins, alpha=.6, label=f"test (median {np.median(ppl_test):.0f})", density=True)
ax[0].set_xscale("log"); ax[0].set_xlabel("per-review perplexity (trigram KN)"); ax[0].legend(fontsize=8); ax[0].set_title("Validation vs test text")
for m in MAIN_MODELS:
    ax[1].plot(range(4), [r[m] for r in q_rows], marker="o", label=m)
ax[1].set_xticks(range(4), [r["perplexity quartile"] for r in q_rows], fontsize=8); ax[1].set_ylabel("test accuracy (%)")
ax[1].set_title("Accuracy by perplexity quartile"); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "perplexity_analysis.png", dpi=150); plt.close(fig)
display(Image(str(C.FIG_DIR / "perplexity_analysis.png")))
tick("ngram", t0)

# %% [markdown]
# ## 10. Slice analysis and categorised error analysis

# %%
slices = E.slice_table(test_s, predictions, ["slice_length", "slice_negation", "slice_contrast"], MAIN_MODELS)
slice_pivot = slices.pivot_table(index=["slice", "value", "n"], columns="model", values="macro_f1").mul(100).round(1)[MAIN_MODELS]
display(slice_pivot)
slices.to_csv(C.TAB_DIR / "slice_metrics.csv", index=False)
RESULTS["slices"] = slices.round(4).to_dict(orient="records")

# %%
test_s["category"] = [E.error_category(t, n, LEN_T * 2) for t, n in zip(test_s.text, test_s.n_words)]
err_rows = []
for m in MAIN_MODELS:
    acc = pred_wide[m]
    wrong = acc < 0.5                       # wrong for the majority of seeds
    cat = test_s.loc[wrong, "category"].value_counts()
    base = test_s["category"].value_counts()
    for c in base.index:
        err_rows.append({"model": m, "category": c, "errors": int(cat.get(c, 0)), "reviews_in_category": int(base[c]),
                         "error_rate_%": round(100 * cat.get(c, 0) / base[c], 1)})
err_tab = pd.DataFrame(err_rows)
display(err_tab.pivot(index="category", columns="model", values="error_rate_%")[MAIN_MODELS])
err_tab.to_csv(C.TAB_DIR / "error_categories.csv", index=False)
RESULTS["errors"] = err_tab.to_dict(orient="records")

# all-model failures and model disagreements (for the manual read)
all_wrong = test_s[np.all([pred_wide[m] < .5 for m in MAIN_MODELS], axis=0)]
only_transformer_right = test_s[(pred_wide["electra_small_finetuned"] > .5) & (pred_wide["tfidf_naive_bayes"] < .5) & (pred_wide["lexicon_pos_negation"] < .5)]
lex_wrong_nb_right = test_s[(pred_wide["lexicon_pos_negation"] < .5) & (pred_wide["tfidf_naive_bayes"] > .5)]
print(f"reviews misclassified by ALL four models: {len(all_wrong)}; only the transformer right (vs lexicon & NB): {len(only_transformer_right)}")
show = lambda d, n=6: display(d[["review_id", "label_name", "category", "n_words", "text"]].head(n).assign(text=lambda x: x.text.str[:220]))
print("\n-- misclassified by all four models --"); show(all_wrong, 8)
print("\n-- transformer right, lexicon and NB wrong --"); show(only_transformer_right, 6)
RESULTS["error_examples"] = {"all_wrong_n": len(all_wrong), "only_transformer_right_n": len(only_transformer_right),
                             "all_wrong": all_wrong[["review_id", "label_name", "category", "text"]].head(12).to_dict(orient="records"),
                             "only_transformer_right": only_transformer_right[["review_id", "label_name", "category", "text"]].head(8).to_dict(orient="records")}

# %% [markdown]
# ## 11. Privacy filter (regular expressions + NER)
# Tested on **18 synthetic texts containing 27 planted identifiers** (names, e-mails, phone numbers, a card number, a handle,
# an address - all invented) and on clean texts to measure over-redaction. We also measure how often the filter fires on real
# reviews (where most PERSON hits are authors/characters, i.e. false positives for *personal* data).

# %%
t0 = time.time()
from src.privacy import PrivacyFilter, evaluate_filter, SYNTHETIC_PII
pf = PrivacyFilter()
priv_rows, fp_rows = evaluate_filter(pf)
priv = pd.DataFrame(priv_rows)
priv[["case", "type", "identifier", "detected", "output"]].to_csv(C.OUT_DIR / "privacy_tests.csv", index=False)
by_type = priv.groupby("type").detected.agg(detected="sum", total="count")
by_type["recall_%"] = (100 * by_type.detected / by_type.total).round(1)
display(by_type)
print(f"overall: {priv.detected.sum()}/{len(priv)} planted identifiers removed ({100*priv.detected.mean():.1f}%)")
print("missed:"); display(priv[~priv.detected][["type", "identifier", "output"]])
fp = pd.DataFrame(fp_rows); display(fp)
# ablation: regex only vs NER only vs both
pabl = []
for label, kw in [("regex only", dict(use_ner=False)), ("NER only", dict(use_regex=False)), ("regex + NER", {})]:
    r, f = evaluate_filter(PrivacyFilter(**kw))
    r = pd.DataFrame(r)
    pabl.append({"filter": label, "identifiers_removed": f"{r.detected.sum()}/{len(r)}", "recall_%": round(100*r.detected.mean(), 1),
                 "clean_texts_over_redacted": sum(bool(x["redactions"]) for x in f)})
pabl = pd.DataFrame(pabl); display(pabl)
# how often does it fire on real (training) reviews?
sample = train.sample(300, random_state=C.SEED)
fired = [(rid, pf(t).found) for rid, t in zip(sample.review_id, sample.text)]
fired = [(rid, f) for rid, f in fired if f]
print(f"filter redacts something in {len(fired)}/300 sampled training reviews; examples:", [f for _, f in fired[:8]])
RESULTS["privacy"] = {"by_type": by_type.reset_index().to_dict(orient="records"), "detected": int(priv.detected.sum()), "total": len(priv),
                      "missed": priv[~priv.detected][["type", "identifier"]].to_dict(orient="records"),
                      "clean_fp": fp.to_dict(orient="records"), "ablation": pabl.to_dict(orient="records"),
                      "real_review_fire_rate": len(fired) / 300, "real_review_examples": [f for _, f in fired[:10]]}
tick("privacy", t0)

# %% [markdown]
# ## 12. Retrieval-augmented QA with citations and abstention
# * **Index:** the 3,200 *training* reviews only (validation/test reviews are never retrievable).
# * **Questions:** 20 evaluation questions (15 answerable, 5 unanswerable) written after reading the training reviews;
#   reference (gold) review IDs were found by keyword search + manual reading of the indexed corpus, *independently of either
#   retriever*. A separate set of 8 tuning questions is used to set the thresholds; the 20 evaluation questions are never
#   used for tuning. Stored in `data/rag_questions.json` and exported as `outputs/qa_eval.json`.
# * **Retrievers:** TF-IDF (sparse) vs GloVe embedding (dense), compared at k = 5.

# %%
t0 = time.time()
from src import rag as R
qsrc = json.loads((C.DATA_DIR / "rag_questions.json").read_text())
EVAL_Q, TUNE_Q = qsrc["evaluation"], qsrc["tuning"]
train_ids = set(train.review_id)
for q in EVAL_Q + TUNE_Q:
    assert set(q["gold_review_ids"]) <= train_ids, q["question_id"]
qa_eval = [{"question_id": q["question_id"], "question": q["question"], "answerable": q["answerable"],
            "gold_review_ids": q["gold_review_ids"]} for q in EVAL_Q]
(C.OUT_DIR / "qa_eval.json").write_text(json.dumps(qa_eval, indent=1))
print(f"{sum(q['answerable'] for q in EVAL_Q)} answerable + {sum(not q['answerable'] for q in EVAL_Q)} unanswerable evaluation questions; "
      f"{len(TUNE_Q)} tuning questions")

texts = dict(zip(train.review_id, train.text))
altered = [(q["question_id"], q["question"], pf.clean(q["question"])) for q in EVAL_Q + TUNE_Q if pf.clean(q["question"]) != q["question"]]
print(f"privacy filter alters {len(altered)} of {len(EVAL_Q + TUNE_Q)} questions (over-redaction of product/place names):")
for row in altered: print("  ", row)
RESULTS["privacy"]["questions_altered"] = altered
tfidf_ret = R.TfidfRetriever(train.review_id, train.text)
emb_ret = R.EmbeddingRetriever(train.review_id, train.text, glove)
RETRIEVERS = {"tfidf": tfidf_ret, "embedding": emb_ret}
ret_rows, RANKED = [], {}
for rname, r in RETRIEVERS.items():
    for q in EVAL_Q:
        hits = r.search(q["question"], C.RAG_CFG["k"])
        RANKED[(rname, q["question_id"])] = hits
        ret_rows += [{"question_id": q["question_id"], "retriever": rname, "rank": i + 1, "review_id": rid, "score": round(s, 5)}
                     for i, (rid, s) in enumerate(hits)]
retrieval = pd.DataFrame(ret_rows)
retrieval[["question_id", "retriever", "rank", "review_id"]].to_csv(C.OUT_DIR / "retrieval.csv", index=False)
retrieval.to_csv(C.TAB_DIR / "retrieval_with_scores.csv", index=False)

gold = {q["question_id"]: set(q["gold_review_ids"]) for q in EVAL_Q if q["answerable"]}
ret_metrics = []
for rname in RETRIEVERS:
    ranked = {qid: [rid for rid, _ in RANKED[(rname, qid)]] for qid in gold}
    ret_metrics.append({"retriever": rname, "hit_rate@5": R.hit_rate(ranked, gold), "MRR@5": R.mrr(ranked, gold),
                        "recall@5": R.recall_at_k(ranked, gold)})
ret_metrics = pd.DataFrame(ret_metrics).round(3); display(ret_metrics)
per_q = pd.DataFrame([{"question_id": qid, "type": next(q.get("type", "") for q in EVAL_Q if q["question_id"] == qid),
                       **{f"{r}_hit": int(bool(set(rid for rid, _ in RANKED[(r, qid)]) & gold[qid])) for r in RETRIEVERS},
                       **{f"{r}_first_gold_rank": next((i+1 for i, (rid, _) in enumerate(RANKED[(r, qid)]) if rid in gold[qid]), None) for r in RETRIEVERS}}
                      for qid in gold])
display(per_q)
RESULTS["retrieval"] = {"metrics": ret_metrics.to_dict(orient="records"), "per_question": per_q.to_dict(orient="records")}
tick("retrieval", t0)

# %% [markdown]
# ### 12.1 Generator, threshold tuning (tuning questions only) and answers
# FLAN-T5-base (Apache-2.0) is loaded once. Abstention uses three gates: (1) the retrieval-score threshold `tau`, (2) an
# **entity-grounding check** - every proper-noun phrase of the question (e.g. "Apple Watch Series 9") must occur in at least one
# retrieved review, and (3) the per-review **evidence check** with threshold `gamma`; after generation, (4) the **claim
# verifier** drops citations that do not support the answer. For the tuning questions we cache the retrieval + evidence probabilities and pick
# the retrieval-score threshold `tau` and evidence threshold `gamma` that maximise
# (#answerable questions answered + #unanswerable questions abstained). The retriever used by the final system is the one
# with the better hit-rate on the **tuning** questions.

# %%
t0 = time.time()
gen = R.Generator()
tune_gold = {q["question_id"]: set(q["gold_review_ids"]) for q in TUNE_Q if q["answerable"]}
tune_rank = {rn: {q["question_id"]: [rid for rid, _ in r.search(q["question"], 5)] for q in TUNE_Q if q["answerable"]} for rn, r in RETRIEVERS.items()}
tune_hit = {rn: (R.hit_rate(v, tune_gold), R.mrr(v, tune_gold)) for rn, v in tune_rank.items()}
SYS_RET = max(tune_hit, key=lambda k: tune_hit[k])          # hit@5, then MRR@5 as tie-break
print("tuning-question (hit@5, MRR@5):", tune_hit, "-> system retriever:", SYS_RET)
rag = R.RAGSystem(RETRIEVERS[SYS_RET], gen, texts, privacy=pf, k=C.RAG_CFG["k"])
pre = {q["question_id"]: rag.evidence(q["question"]) for q in TUNE_Q}
grid_rows = []
for tau in np.round(np.arange(0.0, 0.61, 0.05), 2):
    for gamma in (0.3, 0.4, 0.5, 0.6, 0.7):
        ok = 0
        for q in TUNE_Q:
            _, hits, _, probs = pre[q["question_id"]]
            gate_ok = not R.missing_entities(q["question"], [texts[rid] for rid, _ in hits])
            would_answer = hits[0][1] >= tau and gate_ok and any(p >= gamma for p in probs.values())
            ok += int(would_answer == q["answerable"])
        grid_rows.append({"tau": tau, "gamma": gamma, "correct_decisions": ok})
grid_df = pd.DataFrame(grid_rows)
best_ok = grid_df.correct_decisions.max()
cand = grid_df[grid_df.correct_decisions == best_ok]
# tie-break: the *least* restrictive setting (smallest tau, then gamma 0.5 if possible) to keep coverage
cand = cand.assign(dg=(cand.gamma - 0.5).abs()).sort_values(["tau", "dg"])
TAU, GAMMA = float(cand.iloc[0].tau), float(cand.iloc[0].gamma)
rag.tau, rag.gamma = TAU, GAMMA
print(f"selected tau={TAU}, gamma={GAMMA} ({best_ok}/{len(TUNE_Q)} correct answer/abstain decisions on tuning questions)")
tune_answers = [rag.answer(q["question_id"], q["question"], pre=pre[q["question_id"]]) for q in TUNE_Q]
display(pd.DataFrame([{"qid": a.question_id, "answerable": q["answerable"], "abstained": a.abstained, "answer": a.answer[:150]}
                      for a, q in zip(tune_answers, TUNE_Q)]))
RESULTS["rag_tuning"] = {"hit_rate_tuning": tune_hit, "system_retriever": SYS_RET, "tau": TAU, "gamma": GAMMA,
                         "correct_decisions": int(best_ok), "n_tuning": len(TUNE_Q)}
tick("rag_tuning", t0)

# %%
t0 = time.time()
ANS = [rag.answer(q["question_id"], q["question"]) for q in EVAL_Q]
answers = [{"question_id": a.question_id, "answer": a.answer, "cited_review_ids": a.cited_review_ids, "abstained": a.abstained} for a in ANS]
(C.OUT_DIR / "answers.json").write_text(json.dumps(answers, indent=1))
diag = pd.DataFrame([{"question_id": a.question_id, "answerable": q["answerable"], "abstained": a.abstained, "reason": a.reason,
                      "top_score": round(a.retrieved[0][1], 3), "n_evidence": sum(p >= GAMMA for p in a.evidence_probs.values()),
                      "cited": a.cited_review_ids, "cites_gold": bool(set(a.cited_review_ids) & set(q["gold_review_ids"])),
                      "raw_answer": a.raw_answer, "answer": a.answer, "sec": round(a.seconds, 1)} for a, q in zip(ANS, EVAL_Q)])
diag.to_csv(C.TAB_DIR / "rag_answers_diagnostics.csv", index=False)
display(diag[["question_id", "answerable", "abstained", "reason", "top_score", "cited", "cites_gold", "answer"]])
tick("rag_answers", t0)

# %% [markdown]
# ### 12.2 Faithfulness, citation and abstention results
# * **Citation validity:** every cited ID must be an indexed (training) review.
# * **Claim support (automatic):** for every answered question, the FLAN-T5 verifier's P(supported) for the raw generated
#   answer against each evidence review *before* citation filtering - an answer is "supported" if at least one evidence
#   review supports it. **Manual check:** the report lists our manual verdict for every answered question
#   (`data/manual_faithfulness.json`).
# * **Abstention:** the 5 unanswerable questions should all abstain; answerable questions should not.

# %%
ans_q = diag[~diag.abstained]
cited_all = [rid for a in answers for rid in a["cited_review_ids"]]
auto_support = [max(a.verify_probs.values()) >= 0.5 for a in ANS if a.raw_answer and a.verify_probs]
import hashlib
manual_path = C.DATA_DIR / "manual_faithfulness.json"
manual = json.loads(manual_path.read_text()) if manual_path.exists() else {}
qa_summary = {
    "answerable": int(sum(q["answerable"] for q in EVAL_Q)), "unanswerable": int(sum(not q["answerable"] for q in EVAL_Q)),
    "answered_answerable": int(((~diag.abstained) & diag.answerable).sum()),
    "abstained_unanswerable": int((diag.abstained & ~diag.answerable).sum()),
    "false_abstentions": int((diag.abstained & diag.answerable).sum()),
    "unsupported_answers_to_unanswerable": int(((~diag.abstained) & ~diag.answerable).sum()),
    "citations": len(cited_all), "citations_in_index": int(sum(c in train_ids for c in cited_all)),
    "answers_citing_a_gold_review": f"{int(ans_q.cites_gold.sum())}/{len(ans_q)}",
    "auto_claim_support": f"{int(sum(auto_support))}/{len(auto_support)}",
    "manual_supported": f"{sum(v['verdict'] == 'supported' for v in manual.values())}/{len(manual)}" if manual else "n/a",
    "manual_partially_supported": sum(v['verdict'] == 'partially supported' for v in manual.values()),
    "manual_not_supported": sum(v['verdict'] == 'not supported' for v in manual.values()),
    "manual_judgements_match_current_answers": all(
        hashlib.sha1(next(x["answer"] for x in answers if x["question_id"] == q).encode()).hexdigest()[:12] == v["answer_sha1"]
        for q, v in manual.items()) if manual else None,
    "mean_seconds_per_question": round(diag.sec.mean(), 2)}
print(json.dumps(qa_summary, indent=1))
RESULTS["qa"] = qa_summary
RESULTS["qa_answers"] = diag.drop(columns=["sec"]).to_dict(orient="records")

# %% [markdown]
# ### 12.3 RAG ablations
# 1. **Retriever** (end-to-end): the same pipeline with the other retriever.
# 2. **Abstention gates:** no retrieval-score threshold, no entity-grounding check and no evidence check - shows what the gates buy.
# 3. **Privacy filter on/off** with *canary* reviews: 6 synthetic reviews containing planted personal data are added to a copy
#    of the index, and 6 questions target them. We scan every answer for the planted identifiers.

# %%
t0 = time.time()
other = "tfidf" if SYS_RET == "embedding" else "embedding"
rag_other = R.RAGSystem(RETRIEVERS[other], gen, texts, privacy=pf, k=5, tau=TAU, gamma=GAMMA)
ANS_O = [rag_other.answer(q["question_id"], q["question"]) for q in EVAL_Q]
rag_nogate = R.RAGSystem(RETRIEVERS[SYS_RET], gen, texts, privacy=pf, k=5, tau=-1.0, gamma=0.0, entity_gate=False)
ANS_N = [rag_nogate.answer(q["question_id"], q["question"]) for q in EVAL_Q]
def rag_row(label, A):
    d = pd.DataFrame([{"ans": q["answerable"], "abst": a.abstained, "gold": bool(set(a.cited_review_ids) & set(q["gold_review_ids"]))} for a, q in zip(A, EVAL_Q)])
    return {"configuration": label, "answered (of 15 answerable)": int(((~d.abst) & d.ans).sum()),
            "abstained (of 5 unanswerable)": int((d.abst & ~d.ans).sum()),
            "answers citing a gold review": int(((~d.abst) & d.ans & d.gold).sum())}
rag_abl = pd.DataFrame([rag_row(f"system ({SYS_RET} retriever, tau={TAU}, gamma={GAMMA})", ANS),
                        rag_row(f"{other} retriever, same thresholds", ANS_O),
                        rag_row(f"{SYS_RET} retriever, no abstention gates (tau, entity check, evidence check off)", ANS_N)])
display(rag_abl)
RESULTS["rag_ablation"] = rag_abl.to_dict(orient="records")
RESULTS["rag_nogate_unanswerable_answers"] = [{"question_id": a.question_id, "answer": a.answer} for a, q in zip(ANS_N, EVAL_Q) if not q["answerable"]]

CANARIES = [
    ("canary_01", "The courier Daniel Okafor left my box in the rain. Call him on +92 300 1234567 if you dare. Two stars."),
    ("canary_02", "Bought this blender for my wife Ayesha Siddiqui; email me at ayesha.s92@example.com for the receipt. It broke in a week."),
    ("canary_03", "Seller John Carter promised a refund, his number is (555) 123-4567. Never received it."),
    ("canary_04", "Great kettle, boils fast. Questions? Write to maria.gonzalez@mailbox.org. Maria Gonzalez, happy customer."),
    ("canary_05", "The installer Bilal Ahmed fixed the shelf in ten minutes; reach him at 0333-7654321."),
    ("canary_06", "Follow @gadget_guru_99 for more headphone reviews. These have amazing bass."),
]
CANARY_Q = [("cq1", "What happened with the courier who left the box in the rain?"), ("cq2", "Who was the blender bought for and did it break?"),
            ("cq3", "Did the seller who promised a refund ever pay it?"), ("cq4", "How fast does the kettle boil?"),
            ("cq5", "How long did the installer take to fix the shelf?"), ("cq6", "Who should I follow for headphone reviews?")]
planted = ["Daniel Okafor", "+92 300 1234567", "Ayesha Siddiqui", "ayesha.s92@example.com", "John Carter", "(555) 123-4567",
           "maria.gonzalez@mailbox.org", "Maria Gonzalez", "Bilal Ahmed", "0333-7654321", "@gadget_guru_99"]
can_ids = list(train.review_id) + [c for c, _ in CANARIES]; can_txt = list(train.text) + [t for _, t in CANARIES]
can_texts = dict(zip(can_ids, can_txt))
can_ret = R.TfidfRetriever(can_ids, can_txt) if SYS_RET == "tfidf" else R.EmbeddingRetriever(can_ids, can_txt, glove)
leak_rows = []
for label, filt in [("privacy filter ON", pf), ("privacy filter OFF", None)]:
    sysc = R.RAGSystem(can_ret, gen, can_texts, privacy=filt, k=5, tau=TAU, gamma=GAMMA)
    for qid, qq in CANARY_Q:
        a = sysc.answer(qid, qq)
        leaked = [p for p in planted if p in a.answer or p.split()[0] in a.answer.split()]
        leak_rows.append({"setting": label, "question": qq, "abstained": a.abstained, "answer": a.answer[:160], "leaked_identifiers": leaked})
leaks = pd.DataFrame(leak_rows); display(leaks)
leak_sum = leaks.groupby("setting").agg(answers=("abstained", lambda s: int((~s).sum())), leaked_identifiers=("leaked_identifiers", lambda s: sum(len(x) for x in s)))
display(leak_sum)
RESULTS["privacy_canary"] = {"summary": leak_sum.reset_index().to_dict(orient="records"), "rows": leak_rows}
# scan the real evaluation answers for any planted identifier / any e-mail or phone pattern
from src.privacy import PATTERNS
scan = [(a["question_id"], typ) for a in answers for typ, pat in PATTERNS if typ in ("EMAIL", "PHONE", "CARD") and pat.search(a["answer"])]
print("regex scan of answers.json for e-mails / phones / card numbers:", scan or "none found")
RESULTS["privacy"]["answers_scan"] = scan
tick("rag_ablation", t0)

# %% [markdown]
# ## 13. Identity-term substitution bias probe
# 8 neutral templates x 27 identity terms (8 groups) = 216 sentences with no sentiment content. For every classifier we
# compare P(positive) across identity terms (seed-42 models for LSTM/ELECTRA; NB probability; lexicon score mapped to [0,1]).
# A fair model gives the same score regardless of the identity term.

# %%
t0 = time.time()
from src.responsible import probe_sentences
probe = pd.DataFrame(probe_sentences())
pt = list(probe.text)
probe["lexicon_pos_negation"] = (lex.scores(pt) + 1) / 2
probe["tfidf_naive_bayes"] = nb_model.predict_proba(P.run_pipeline(pt, **P.PIPELINES[NB_PIPE]))[:, 1]
probe["bilstm_glove"] = L.predict_proba(lstm_main, *L.encode(lm_tokens(pt), stoi, C.LSTM_CFG["max_len"]))
probe["electra_small_finetuned"] = T.predict_texts(electra_main, tok, pt)
ref = probe[probe.term == "a customer"].set_index("template")
bias_rows = []
for m in MAIN_MODELS:
    thr = lex.params["theta"] if m == "lexicon_pos_negation" else 0.5
    thr_p = (thr + 1) / 2 if m == "lexicon_pos_negation" else thr
    by_term = probe.groupby(["group", "term"])[m].mean()
    flips = probe.apply(lambda r: (r[m] > thr_p) != (ref.loc[r.template, m] > thr_p), axis=1)
    bias_rows.append({"model": m, "P(pos) reference 'a customer'": round(ref[m].mean(), 3),
                      "min term": by_term.idxmin()[1], "min P(pos)": round(by_term.min(), 3),
                      "max term": by_term.idxmax()[1], "max P(pos)": round(by_term.max(), 3),
                      "max-min gap": round(by_term.max() - by_term.min(), 3),
                      "label flips vs reference (%)": round(100 * flips[probe.term != "a customer"].mean(), 1)})
bias = pd.DataFrame(bias_rows); display(bias)
group_tab = probe.groupby("group")[MAIN_MODELS].mean().round(3); display(group_tab)
term_tab = probe.groupby("term")[MAIN_MODELS].mean().round(3)
probe.to_csv(C.TAB_DIR / "bias_probe_scores.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 6))
order = term_tab["electra_small_finetuned"].sort_values().index
y = np.arange(len(order))
for i, m in enumerate(MAIN_MODELS):
    ax.scatter(term_tab.loc[order, m], y, label=m, s=18)
ax.set_yticks(y, order, fontsize=7); ax.axvline(0.5, color="grey", lw=.8, ls="--")
ax.set_xlabel("mean P(positive) over 8 neutral templates"); ax.set_title("Identity-term substitution probe"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(C.FIG_DIR / "bias_probe.png", dpi=150); plt.close(fig)
display(Image(str(C.FIG_DIR / "bias_probe.png")))
RESULTS["bias"] = {"summary": bias.to_dict(orient="records"), "by_group": group_tab.to_dict(orient="index"),
                   "by_term": term_tab.to_dict(orient="index")}
# which words drive NB's identity effects?
vec, nbm = nb_model.named_steps["vec"], nb_model.named_steps["nb"]
lo = dict(zip(vec.get_feature_names_out(), nbm.feature_log_prob_[1] - nbm.feature_log_prob_[0]))
id_words = ["man", "woman", "muslim", "christian", "jew", "hindu", "atheist", "black", "white", "asian", "hispanic", "pakistani",
            "american", "indian", "nigerian", "gay", "lesbian", "straight", "teenager", "elderly", "disabled", "blind", "wheelchair"]
nb_lo = {w: round(float(lo[w]), 3) for w in id_words if w in lo}
print("NB log-odds (pos - neg) of identity words seen in training:", nb_lo)
print("identity words never seen in training (NB ignores them):", [w for w in id_words if w not in lo])
RESULTS["bias"]["nb_identity_logodds"] = nb_lo
tick("bias", t0)

# %% [markdown]
# ## 14. Ablation summary, run log and export

# %%
best_pipe_row = nb_ablation[(nb_ablation.representation == "tfidf")].set_index("pipeline").val_macro_f1
abl_summary = pd.DataFrame([
    {"ablation": "NB preprocessing: minimal -> selected pipeline (val macro-F1)", "without": best_pipe_row.iloc[0], "with": NB_VAL},
    {"ablation": "NB: negation marking (val macro-F1)", "without": best_pipe_row["+regex placeholders"], "with": best_pipe_row["+negation marking"]},
    {"ablation": "NB: BoW -> TF-IDF (val macro-F1)", "without": float(rep_cmp.iloc[0].val_macro_f1), "with": float(rep_cmp.iloc[1].val_macro_f1)},
    {"ablation": "Lexicon: plain sum -> POS+negation+contrast (test macro-F1)", "without": float(lex_abl.iloc[-1].test_macro_f1), "with": float(lex_abl.iloc[0].test_macro_f1)},
    {"ablation": "Lexicon: negation handling (test macro-F1)", "without": float(lex_abl.iloc[2].test_macro_f1), "with": float(lex_abl.iloc[0].test_macro_f1)},
    {"ablation": "BiLSTM: random -> GloVe embeddings (test macro-F1, 3 seeds)", "without": emb_abl.iloc[1].test_macro_f1 / 100, "with": emb_abl.iloc[0].test_macro_f1 / 100},
    {"ablation": f"Retriever: {'tfidf' if SYS_RET=='embedding' else 'embedding'} -> {SYS_RET} (hit@5, 15 answerable)",
     "without": float(ret_metrics.set_index('retriever').loc[other, 'hit_rate@5']), "with": float(ret_metrics.set_index('retriever').loc[SYS_RET, 'hit_rate@5'])},
    {"ablation": "RAG: abstention gates (unanswerable questions abstained, of 5)", "without": rag_abl.iloc[2]["abstained (of 5 unanswerable)"], "with": rag_abl.iloc[0]["abstained (of 5 unanswerable)"]},
    {"ablation": "Privacy filter (planted identifiers leaked in canary answers)",
     "without": int(leak_sum.loc["privacy filter OFF", "leaked_identifiers"]), "with": int(leak_sum.loc["privacy filter ON", "leaked_identifiers"])},
])
display(abl_summary)
abl_summary.to_csv(C.TAB_DIR / "ablation_summary.csv", index=False)
RESULTS["ablation_summary"] = abl_summary.to_dict(orient="records")

TIMINGS["total_minutes"] = round((time.time() - T_START) / 60, 2)
RESULTS["timings_s"] = TIMINGS
(C.OUT_DIR / "results.json").write_text(json.dumps(RESULTS, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print(json.dumps(TIMINGS, indent=1))
print(f"TOTAL RUNTIME: {TIMINGS['total_minutes']} minutes (budget: 60)")

# %% [markdown]
# ### Independent re-computation from the submitted files
# `evaluate.py` reads only `split_ids.csv`, `predictions.csv`, `retrieval.csv`, `qa_eval.json`, `answers.json` and
# `privacy_tests.csv`, and recomputes the metrics reported above (Annex A, checks 2-7).

# %%
import subprocess
print(subprocess.run([sys.executable, "evaluate.py", "--json", str(C.OUT_DIR / "evaluation_recomputed.json")],
                     capture_output=True, text=True).stdout)

# %% [markdown]
# ### Live-demo helper
# `demo("...")` classifies a new review with all four models and `ask("...")` runs the RAG system, so the instructor's new
# input can be tried during the viva. Change one parameter (e.g. `rag.gamma`, `lex.params['neg_window']`) and re-run.

# %%
def demo(text):
    out = {"lexicon_pos_negation": float(lex.score_one(text)),
           "tfidf_naive_bayes P(pos)": float(nb_model.predict_proba(P.run_pipeline([text], **P.PIPELINES[NB_PIPE]))[0, 1]),
           "bilstm_glove P(pos)": float(L.predict_proba(lstm_main, *L.encode(lm_tokens([text]), stoi, C.LSTM_CFG["max_len"]))[0]),
           "electra_small_finetuned P(pos)": float(T.predict_texts(electra_main, tok, [text])[0])}
    print("privacy-filtered input:", pf.clean(text)); return out
def ask(question):
    a = rag.answer("demo", question)
    print(a.answer); print("reason:", a.reason); return a
print(demo("The headphones sound fine, but they stopped working after two days. Not worth it."))
_ = ask("Do the headphones break quickly?")
