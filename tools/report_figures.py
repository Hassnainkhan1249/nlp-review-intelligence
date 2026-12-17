"""Extra figures for the report, drawn from outputs/results.json (no re-computation)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "outputs" / "results.json").read_text())
FIG = ROOT / "outputs" / "figures"
MODELS = ["lexicon_pos_negation", "tfidf_naive_bayes", "bilstm_glove", "electra_small_finetuned"]
NICE = {"lexicon_pos_negation": "Lexicon\n(POS + negation)", "tfidf_naive_bayes": "TF-IDF +\nNaive Bayes",
        "bilstm_glove": "BiLSTM\n(GloVe)", "electra_small_finetuned": "ELECTRA-small\n(fine-tuned)"}
COL = ["#8c8c8c", "#4c78a8", "#f58518", "#54a24b"]

# 1. headline comparison --------------------------------------------------
tm = R["test_metrics"]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
x = range(len(MODELS))
f1 = [tm[m]["macro_f1"] for m in MODELS]
sd = [tm[m]["macro_f1_std"] for m in MODELS]
bars = ax.bar(x, f1, yerr=sd, capsize=4, color=COL, width=0.6)
for b, v, s in zip(bars, f1, sd):
    ax.text(b.get_x() + b.get_width() / 2, v + s + 0.6, f"{v:.1f}", ha="center", fontsize=9)
ax.set_xticks(list(x), [NICE[m] for m in MODELS], fontsize=8)
ax.set_ylim(60, 100); ax.set_ylabel("test macro-F1 (%)")
ax.set_title("Held-out test macro-F1 (neural models: mean ± std over 3 seeds)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "model_comparison.png", dpi=170); plt.close(fig)

# 2. slices ---------------------------------------------------------------
sl = pd.DataFrame(R["slices"])
sl["label"] = sl["slice"] + ": " + sl["value"]
order = ["length: short", "length: long", "negation: no negation", "negation: has negation",
         "contrast: no contrast", "contrast: has contrast (mixed)"]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
w = 0.2
for i, m in enumerate(MODELS):
    d = sl[sl.model == m].set_index("label").loc[order]
    ax.bar([j + (i - 1.5) * w for j in range(len(order))], 100 * d.macro_f1, width=w, color=COL[i],
           label=NICE[m].replace("\n", " "))
ax.set_xticks(range(len(order)), [o.split(": ")[1] for o in order], fontsize=8)
ax.set_ylim(60, 100); ax.set_ylabel("test macro-F1 (%)")
ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
for j, lab in enumerate(["length", "", "negation", "", "contrast", ""]):
    if lab:
        ax.text(j + 0.5, 98, lab, ha="center", fontsize=8, color="#555")
ax.set_title("Per-slice macro-F1 on the test set", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "slice_metrics.png", dpi=170); plt.close(fig)

# 3. RAG pipeline diagram -------------------------------------------------
steps = [("Question", "privacy filter\n(regex + NER)"),
         ("Retrieve top-5", "TF-IDF or GloVe\nfrom 3,200 train reviews"),
         ("Gate 1-2", "score >= tau;\nentities present"),
         ("Gate 3", "FLAN-T5 evidence\ncheck P(yes) >= gamma"),
         ("Generate", "FLAN-T5 answer from\nsupporting reviews"),
         ("Gate 4", "claim verifier keeps\nsupporting citations"),
         ("Output", "privacy filter;\nanswer + review IDs")]
fig, ax = plt.subplots(figsize=(9.6, 2.1))
ax.axis("off")
n = len(steps)
for i, (h, t) in enumerate(steps):
    x0 = i * 1.37
    box = FancyBboxPatch((x0, 0.1), 1.17, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                         fc="#eef3f9" if not h.startswith("Gate") else "#fff4e5", ec="#4c78a8" if not h.startswith("Gate") else "#f58518")
    ax.add_patch(box)
    ax.text(x0 + 0.585, 0.72, h, ha="center", va="center", fontsize=8.5, weight="bold")
    ax.text(x0 + 0.585, 0.38, t, ha="center", va="center", fontsize=6.8)
    if i < n - 1:
        ax.annotate("", xy=(x0 + 1.37, 0.5), xytext=(x0 + 1.19, 0.5), arrowprops=dict(arrowstyle="->", lw=1))
ax.text(4.1, -0.12, "any gate that fails -> abstain: \"Insufficient evidence in the indexed reviews\"", ha="center",
        fontsize=7.5, color="#b45f06")
ax.set_xlim(-0.05, n * 1.37); ax.set_ylim(-0.25, 1.0)
fig.tight_layout(); fig.savefig(FIG / "rag_pipeline.png", dpi=170); plt.close(fig)
print("figures written to", FIG)
