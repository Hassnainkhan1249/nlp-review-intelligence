"""Metrics, confusion matrices, slices and error categorisation."""
from __future__ import annotations

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from .preprocess import NEGATORS

LABELS = ["negative", "positive"]


def metrics(y_true, y_pred) -> dict:
    """Accuracy, per-class P/R/F1 and macro P/R/F1 (labels: 0=neg, 1=pos)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    for i, lab in enumerate(LABELS):
        out[f"precision_{lab}"], out[f"recall_{lab}"], out[f"f1_{lab}"] = p[i], r[i], f[i]
    out["macro_precision"], out["macro_recall"], out["macro_f1"] = p.mean(), r.mean(), f.mean()
    return out


def summarise(pred_df: pd.DataFrame) -> pd.DataFrame:
    """pred_df columns: model, seed, true_label, predicted_label (strings).
    Returns per-model mean (and std across seeds) of every metric."""
    rows = []
    for (model, seed), g in pred_df.groupby(["model", "seed"]):
        yt = (g.true_label == "positive").astype(int)
        yp = (g.predicted_label == "positive").astype(int)
        rows.append({"model": model, "seed": seed, **metrics(yt, yp)})
    per_seed = pd.DataFrame(rows)
    agg = per_seed.groupby("model").agg(["mean", "std"])
    return per_seed, agg


def plot_confusions(pred_df: pd.DataFrame, order, path):
    fig, axes = plt.subplots(1, len(order), figsize=(3.2 * len(order), 3.1))
    for ax, model in zip(np.atleast_1d(axes), order):
        g = pred_df[pred_df.model == model]
        cm = confusion_matrix(g.true_label, g.predicted_label, labels=LABELS)
        n_seeds = g.seed.nunique()
        cm_avg = cm / n_seeds
        ax.imshow(cm_avg, cmap="Blues", vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm_avg[i, j]:.1f}" if n_seeds > 1 else f"{cm[i, j]}", ha="center", va="center",
                        color="white" if cm_avg[i, j] > cm_avg.max() / 2 else "black", fontsize=11)
        ax.set_xticks([0, 1], ["neg", "pos"]); ax.set_yticks([0, 1], ["neg", "pos"])
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(model + (f"\n(mean of {n_seeds} seeds)" if n_seeds > 1 else ""), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slices (predefined before looking at test results)
# ---------------------------------------------------------------------------
RE_NEG = re.compile(r"\b(not|no|never|nothing|none|nobody|neither|nor|without|cannot)\b|n't\b", re.I)
RE_CONTRAST = re.compile(r"\b(but|however|although|though|yet)\b", re.I)


def add_slices(df: pd.DataFrame, len_threshold: int) -> pd.DataFrame:
    df = df.copy()
    df["n_words"] = df["text"].str.split().str.len()
    df["slice_length"] = np.where(df["n_words"] > len_threshold, "long", "short")
    df["slice_negation"] = np.where(df["text"].str.contains(RE_NEG), "has negation", "no negation")
    df["slice_contrast"] = np.where(df["text"].str.contains(RE_CONTRAST), "has contrast (mixed)", "no contrast")
    return df


def slice_table(test_df: pd.DataFrame, pred_df: pd.DataFrame, slice_cols, models) -> pd.DataFrame:
    rows = []
    merged = pred_df.merge(test_df[["review_id"] + slice_cols], on="review_id")
    for col in slice_cols:
        for val, g in merged.groupby(col):
            for m in models:
                gm = g[g.model == m]
                accs, f1s = [], []
                for _, gs in gm.groupby("seed"):
                    yt = (gs.true_label == "positive").astype(int)
                    yp = (gs.predicted_label == "positive").astype(int)
                    accs.append(accuracy_score(yt, yp))
                    f1s.append(f1_score(yt, yp, average="macro", zero_division=0))
                rows.append({"slice": col.replace("slice_", ""), "value": val, "model": m,
                             "n": int(gm.review_id.nunique()), "accuracy": np.mean(accs), "macro_f1": np.mean(f1s)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Error categories (rule-based tags, then a manual read of samples)
# ---------------------------------------------------------------------------
RE_SARC = re.compile(r"\b(yeah right|oh great|thanks a lot|just great|what a joke|lol)\b|!\s*\?|\?\s*!", re.I)
RE_COMPARE = re.compile(r"\b(better than|worse than|compared to|unlike|instead of|than the)\b", re.I)
RE_EXPECT = re.compile(r"\b(expected|hoped|supposed to|should have|would have|wanted to)\b", re.I)


def error_category(text: str, n_words: int, long_threshold: int) -> str:
    """Assign the *first* matching category (ordered from most to least specific)."""
    t = text.lower()
    if RE_SARC.search(t):
        return "sarcasm / irony marker"
    if RE_CONTRAST.search(t):
        return "mixed sentiment (contrast)"
    if RE_NEG.search(t):
        return "negation"
    if RE_EXPECT.search(t) or RE_COMPARE.search(t):
        return "unmet expectation / comparison"
    if n_words > long_threshold:
        return "long review (diluted / truncated)"
    if n_words < 25:
        return "very short / little evidence"
    return "other (domain vocabulary, label noise)"
