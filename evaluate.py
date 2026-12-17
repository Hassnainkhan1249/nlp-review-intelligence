#!/usr/bin/env python
"""Stand-alone evaluation of the submitted output files (Annex A, checks 2-7).

Reads ONLY the submission files, recomputes every headline number and prints
them, so an instructor can verify the report without re-training anything:

    python evaluate.py                # uses ./outputs
    python evaluate.py --out outputs --json outputs/evaluation_recomputed.json

Files read
    outputs/split_ids.csv     review_id, split
    outputs/predictions.csv   review_id, model, seed, true_label, predicted_label
    outputs/retrieval.csv     question_id, retriever, rank, review_id
    outputs/qa_eval.json      [{question_id, question, answerable, gold_review_ids}]
    outputs/answers.json      [{question_id, answer, cited_review_ids, abstained}]
    outputs/privacy_tests.csv (optional) synthetic PII detection rows
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

LABELS = ["negative", "positive"]


def cls_metrics(g):
    p, r, f, _ = precision_recall_fscore_support(g.true_label, g.predicted_label, labels=LABELS, zero_division=0)
    m = {"accuracy": accuracy_score(g.true_label, g.predicted_label)}
    for i, lab in enumerate(LABELS):
        m[f"precision_{lab}"], m[f"recall_{lab}"], m[f"f1_{lab}"] = p[i], r[i], f[i]
    m["macro_precision"], m["macro_recall"], m["macro_f1"] = p.mean(), r.mean(), f.mean()
    return m


def main(out: Path, json_path: Path | None):
    report, problems = {}, []
    split = pd.read_csv(out / "split_ids.csv")
    pred = pd.read_csv(out / "predictions.csv")
    ret = pd.read_csv(out / "retrieval.csv")
    qa = json.loads((out / "qa_eval.json").read_text())
    ans = json.loads((out / "answers.json").read_text())

    # ---------------- check 2: splits ---------------------------------
    assert split.review_id.is_unique, "duplicate review_id in split_ids.csv"
    sets = {s: set(split.review_id[split.split == s]) for s in ("train", "validation", "test")}
    overlap = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]}
    report["split_sizes"] = {s: len(v) for s, v in sets.items()}
    report["split_overlap"] = overlap
    if any(overlap.values()):
        problems.append(f"split overlap {overlap}")
    bad = set(pred.review_id) - sets["test"]
    if bad:
        problems.append(f"{len(bad)} predictions are not on test reviews")
    print("Split sizes:", report["split_sizes"], "| overlap:", overlap)

    # ---------------- checks 2-3: classification ----------------------
    rows = []
    for (model, seed), g in pred.groupby(["model", "seed"]):
        if len(g) != len(sets["test"]) or g.review_id.nunique() != len(g):
            problems.append(f"{model}/{seed}: {len(g)} rows for {len(sets['test'])} test reviews")
        rows.append({"model": model, "seed": seed, **cls_metrics(g)})
    per_seed = pd.DataFrame(rows)
    mean = per_seed.drop(columns="seed").groupby("model").mean()
    std = per_seed.drop(columns="seed").groupby("model").std().fillna(0)
    n_seeds = per_seed.groupby("model").seed.nunique()
    print("\nHeld-out test metrics (mean over seeds; std in brackets):")
    show = pd.DataFrame({c: [f"{100*mean.loc[m, c]:.2f} ({100*std.loc[m, c]:.2f})" for m in mean.index]
                         for c in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "f1_negative", "f1_positive"]},
                        index=mean.index)
    show["seeds"] = n_seeds
    print(show.to_string())
    print("\nConfusion matrices (rows = true neg/pos, cols = predicted neg/pos; summed over seeds):")
    for model, g in pred.groupby("model"):
        print(f"  {model}: {confusion_matrix(g.true_label, g.predicted_label, labels=LABELS).tolist()}")
    report["classification_mean"] = mean.round(6).to_dict(orient="index")
    report["classification_std"] = std.round(6).to_dict(orient="index")
    report["classification_per_seed"] = per_seed.round(6).to_dict(orient="records")

    # ---------------- check 4: retrieval ------------------------------
    gold = {q["question_id"]: set(q["gold_review_ids"]) for q in qa if q["answerable"]}
    unans = [q["question_id"] for q in qa if not q["answerable"]]
    report["n_questions"] = {"answerable": len(gold), "unanswerable": len(unans)}
    for q in qa:
        missing = set(q["gold_review_ids"]) - sets["train"]
        if missing:
            problems.append(f"{q['question_id']}: gold ids not in indexed (train) corpus: {missing}")
    report["retrieval"] = {}
    print(f"\nRetrieval on {len(gold)} answerable questions:")
    for r, g in ret.groupby("retriever"):
        ranked = {q: list(gq.sort_values("rank").review_id) for q, gq in g.groupby("question_id")}
        k = int(g["rank"].max())
        hits = [len(set(ranked.get(q, [])[:5]) & gold[q]) > 0 for q in gold]
        rr = []
        for q in gold:
            rank = next((i for i, rid in enumerate(ranked.get(q, [])[:5], 1) if rid in gold[q]), None)
            rr.append(1 / rank if rank else 0.0)
        rec = [len(set(ranked.get(q, [])[:5]) & gold[q]) / len(gold[q]) for q in gold]
        prec = [len(set(ranked.get(q, [])[:5]) & gold[q]) / 5 for q in gold]
        report["retrieval"][r] = {"hit_rate@5": float(np.mean(hits)), "mrr@5": float(np.mean(rr)),
                                  "recall@5": float(np.mean(rec)), "precision@5": float(np.mean(prec)), "k": k}
        print(f"  {r:12s} hit@5={np.mean(hits):.3f}  MRR@5={np.mean(rr):.3f}  recall@5={np.mean(rec):.3f}  precision@5={np.mean(prec):.3f}")

    # ---------------- checks 5-6: citations and abstention ------------
    a = {x["question_id"]: x for x in ans}
    if set(a) != {q["question_id"] for q in qa}:
        problems.append("answers.json question ids differ from qa_eval.json")
    cited_all = [rid for x in ans for rid in x["cited_review_ids"]]
    invalid = [rid for rid in cited_all if rid not in sets["train"]]
    answered = [q for q in gold if not a[q]["abstained"]]
    cite_hit = [len(set(a[q]["cited_review_ids"]) & gold[q]) > 0 for q in answered]
    no_cite = [x["question_id"] for x in ans if not x["abstained"] and not x["cited_review_ids"]]
    report["qa"] = {
        "answered_answerable": len(answered), "abstained_answerable": len(gold) - len(answered),
        "abstained_unanswerable": sum(a[q]["abstained"] for q in unans), "n_unanswerable": len(unans),
        "abstention_accuracy_unanswerable": float(np.mean([a[q]["abstained"] for q in unans])) if unans else None,
        "coverage_answerable": len(answered) / len(gold) if gold else None,
        "citations_total": len(cited_all), "citations_not_in_index": len(invalid),
        "answered_without_citation": no_cite,
        "answers_citing_a_gold_review": float(np.mean(cite_hit)) if cite_hit else None,
    }
    if invalid:
        problems.append(f"cited ids not in index: {invalid}")
    print("\nQA:", json.dumps(report["qa"], indent=1))

    # ---------------- check 7: privacy (optional file) ------------------
    pt = out / "privacy_tests.csv"
    if pt.exists():
        p = pd.read_csv(pt)
        det = p.groupby("type").detected.agg(["sum", "count"])
        report["privacy"] = {"detected": int(p.detected.sum()), "total": int(len(p)),
                             "by_type": det.astype(int).to_dict(orient="index")}
        print(f"\nPrivacy filter: {p.detected.sum()}/{len(p)} planted identifiers removed")
        print(det.to_string())
        leaks = []
        planted = list(p.identifier)
        for x in ans:
            for ident in planted:
                if ident in x["answer"]:
                    leaks.append((x["question_id"], ident))
        report["privacy"]["planted_identifiers_found_in_answers"] = leaks
        print("Planted identifiers found in answers.json:", leaks or "none")

    # ---------------- manual faithfulness verdicts (optional file) -------
    mf = out.parent / "data" / "manual_faithfulness.json"
    if mf.exists():
        import hashlib
        man = json.loads(mf.read_text())
        verdicts = [v["verdict"] for v in man.values()]
        stale = [q for q, v in man.items()
                 if q in a and hashlib.sha1(a[q]["answer"].encode()).hexdigest()[:12] != v["answer_sha1"]]
        report["manual_faithfulness"] = {k: verdicts.count(k) for k in ("supported", "partially supported", "not supported")}
        report["manual_faithfulness"]["judged_answers"] = len(man)
        print("\nManual claim-support verdicts:", report["manual_faithfulness"])
        if stale:
            problems.append(f"manual verdicts refer to different answer text for {stale}")

    report["problems"] = problems
    print("\nProblems:", problems or "none")
    if json_path:
        json_path.write_text(json.dumps(report, indent=1, default=float))
        print("wrote", json_path)
    return 0 if not problems else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "outputs"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    sys.exit(main(Path(args.out), Path(args.json) if args.json else None))
