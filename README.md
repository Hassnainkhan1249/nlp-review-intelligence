# Trustworthy Review Intelligence — COMP-441 NLP CCP

> **Author:** Fatima (B23F0001CS038), PAF-IAST. This is her Complex Computing Problem (CCP) for COMP-441 Natural Language Processing.
> Shared on this GitHub profile **with the author's permission**. All credit for the work belongs to her.


Sentiment analysis (4 classifier families) + retrieval-augmented question answering with citations and abstention + a
responsible-AI audit, on a reproducible 4,000-review subset of **Amazon Review Polarity**.

Student: **Fatima** — Reg. No. `B23F0001CS038` · Instructor: Dr. Arslan Ali Raza · PAF-IAST, Fall 2026

## Package contents

| Path | What it is |
|---|---|
| `CCP_NLP_Review_Intelligence.ipynb` | The end-to-end notebook (executed, with all outputs and the run log). |
| `src/` | Modules used by the notebook: `data`, `preprocess`, `lexicon`, `classical`, `embeddings`, `lstm`, `transformer_clf`, `ngram`, `privacy`, `rag`, `evaluation`, `responsible`, `config`, `hf`. |
| `evaluate.py` | Re-computes every headline number **from the output files only** (Annex A checks 2–7). |
| `requirements.txt` | Exact library versions used for the reported run. |
| `data/rag_questions.json` | 20 evaluation + 8 tuning questions with reference (gold) review IDs. |
| `data/manual_faithfulness.json` | Manual claim-support verdict for every non-abstained answer. |
| `outputs/split_ids.csv` | `review_id, split` for all 4,000 reviews (80/10/10, stratified, seed 42). |
| `outputs/predictions.csv` | `review_id, model, seed, true_label, predicted_label` — held-out test set, 4 models (3 seeds for neural models). |
| `outputs/retrieval.csv` | `question_id, retriever, rank, review_id` — top-5 for both retrievers, all 20 questions. |
| `outputs/qa_eval.json` | `question_id, question, answerable, gold_review_ids` (15 answerable + 5 unanswerable). |
| `outputs/answers.json` | `question_id, answer, cited_review_ids, abstained` produced by the RAG system. |
| `outputs/privacy_tests.csv` | Synthetic PII test cases and whether each planted identifier was removed. |
| `outputs/results.json` | Every number reported in the report, written by the notebook. |
| `outputs/evaluation_recomputed.json` | Output of `evaluate.py`. |
| `outputs/reproducibility_check.json` | Two complete runs compared: identical predictions, retrieval and answers. |
| `tools/` | Notebook source, report/slides/model-card builders, run-comparison script. |
| `outputs/tables/`, `outputs/figures/` | All tables and figures used in the report. |
| `report/CCP_Report_Fatima.pdf` | Project report, compiled from LaTeX (model card in section 7.7, requirement coverage matrix in Appendix A). |
| `report/latex/` | LaTeX source of the report (`CCP_Report_Fatima.tex`, figures, PAF-IAST logo); rebuild with `pdflatex` twice, or regenerate the source with `python tools/build_report_tex.py`. |
| `report/Model_Card.md` | One-page model card. |
| `slides/CCP_Presentation_Fatima.pptx` (+ `.pdf`) | Presentation slides for the demo/viva. |

Review **text is not redistributed** (see report §2/§7 on licence and copyright); only IDs. The notebook downloads the public
data itself.

## How to run (≈ 40 min on a 2-core CPU, faster on a lab PC; no GPU needed)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace CCP_NLP_Review_Intelligence.ipynb --ExecutePreprocessor.timeout=3600
python evaluate.py                                        # recompute metrics from outputs/
```

Google Colab: upload the folder (or the ZIP and `!unzip`), `%cd` into it, `!pip install -r requirements.txt`, then *Run all*.

The notebook downloads, at **pinned commits** (see `src/config.py`):
* dataset `fancyzhx/amazon_polarity` — file `amazon_polarity/test-00000-of-00001.parquet` (commit `9d9c45c1…`);
* `google/electra-small-discriminator` (fine-tuned classifier), `google/flan-t5-base` (RAG generator);
* GloVe 6B-300d (`sentence-transformers/average_word_embeddings_glove.6B.300d`);
* NLTK data (punkt, tagger, WordNet, stop words, VADER lexicon) and spaCy `en_core_web_sm`.

**Offline lab machine:** copy the model folders into one directory named `<org>__<model>` (e.g. `google__flan-t5-base`) and
set `CCP_MODEL_DIR=/path/to/that/dir`; put the GloVe files in a folder and set `CCP_GLOVE_DIR`. The data parquet is cached in
`data/` after the first run.

## Sampling instructions (rebuilding the subset without the notebook)

1. Load the original Amazon Polarity **test** split (400,000 rows); `text = title + ". " + content`.
2. Drop duplicates on the lower-cased, punctuation-stripped text (11 removed).
3. `sklearn.model_selection.train_test_split(df, train_size=4000, stratify=label, random_state=42)`.
4. Split 80/10/10 with two further stratified `train_test_split` calls (`random_state=42`). The review ID is
   `amzpol_test_<row index in the original split, 6 digits>`; `outputs/split_ids.csv` lists all of them.

## Reproducibility notes

* Seeds: 42 for data splitting and deterministic models; 42/43/44 for the BiLSTM and ELECTRA runs. Thread count is the
  machine default; set `CCP_TORCH_THREADS` to fix it.
* The reported run was made on CPU (Python 3.13, PyTorch 2.15). Different CPUs/GPUs or library versions can change neural
  results by a fraction of a point; Annex A's ±1.5 pp macro-F1 tolerance covers this. The notebook was run twice and the
  outputs compared (report §4).
* Live demo: the last notebook cells define `demo("any review text")` and `ask("any question")`.
