"""Compare two complete runs of the notebook (Annex A check 1: reproducibility).

usage: python tools/compare_runs.py <outputs_run_A> <outputs_run_B> [result.json]
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

a, b = Path(sys.argv[1]), Path(sys.argv[2])
out = {}
pa, pb = pd.read_csv(a / "predictions.csv"), pd.read_csv(b / "predictions.csv")
m = pa.merge(pb, on=["review_id", "model", "seed", "true_label"], suffixes=("_a", "_b"))
out["prediction_rows"] = len(m)
out["identical_predictions"] = int((m.predicted_label_a == m.predicted_label_b).sum())
f1 = {}
for model, g in m.groupby("model"):
    fa = g.groupby("seed").apply(lambda x: f1_score(x.true_label, x.predicted_label_a, average="macro")).mean()
    fb = g.groupby("seed").apply(lambda x: f1_score(x.true_label, x.predicted_label_b, average="macro")).mean()
    f1[model] = {"run_a": round(100 * fa, 2), "run_b": round(100 * fb, 2), "abs_diff_pp": round(100 * abs(fa - fb), 2)}
out["macro_f1"] = f1
ra, rb = pd.read_csv(a / "retrieval.csv"), pd.read_csv(b / "retrieval.csv")
out["retrieval_identical"] = bool(ra.equals(rb))
aa, ab = json.loads((a / "answers.json").read_text()), json.loads((b / "answers.json").read_text())
out["answers_identical"] = aa == ab
out["split_ids_identical"] = bool(pd.read_csv(a / "split_ids.csv").equals(pd.read_csv(b / "split_ids.csv")))
ta = json.loads((a / "results.json").read_text())["timings_s"]["total_minutes"]
tb = json.loads((b / "results.json").read_text())["timings_s"]["total_minutes"]
out["runtime_minutes"] = {"run_a": ta, "run_b": tb}
print(json.dumps(out, indent=1))
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
