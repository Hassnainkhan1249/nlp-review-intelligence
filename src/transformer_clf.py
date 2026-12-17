"""Fine-tuning a pre-trained transformer (ELECTRA-small) for sentiment.

Model: google/electra-small-discriminator (Clark et al. 2020, Apache-2.0,
14M parameters).  Chosen because it fine-tunes to near-BERT-base accuracy on
sentiment benchmarks while fitting three seeds inside the 60-minute CPU
budget (DistilBERT-base needed ~5x the time per epoch on our test machine).

Training: AdamW (lr 2e-4), linear warm-up/decay, 2 epochs, batch 32, max 128
WordPiece tokens, length-bucketed batches; best epoch picked on validation macro-F1.  Input = raw review text (title + content) with light
normalisation only: the WordPiece tokenizer handles case and morphology and
was pre-trained on un-stemmed text, so stemming would hurt.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.metrics import f1_score

from . import config as C
from .hf import from_pretrained


def load_tokenizer(name=C.TRANSFORMER_NAME):
    from transformers import AutoTokenizer
    return from_pretrained(AutoTokenizer, name)


def tokenize(tok, texts, max_len):
    enc = tok(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def _predict(model, ids, mask, bs=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            m = mask[i:i + bs]
            L = int(m.sum(1).max())          # trim padding for speed
            logits = model(input_ids=ids[i:i + bs, :L], attention_mask=m[:, :L]).logits
            out.append(torch.softmax(logits, -1)[:, 1])
    return torch.cat(out).numpy()


def _length_buckets(lengths, batch_size, g):
    """Group reviews of similar length into the same mini-batch (after a random
    shuffle inside 'pools' of 50 batches) so that little time is spent on padding.
    This keeps three seeds of fine-tuning inside the CPU time budget."""
    idx = torch.randperm(len(lengths), generator=g)
    pool = batch_size * 50
    batches = []
    for i in range(0, len(idx), pool):
        chunk = idx[i:i + pool]
        chunk = chunk[torch.argsort(lengths[chunk], stable=True)]
        batches += [chunk[j:j + batch_size] for j in range(0, len(chunk), batch_size)]
    return batches


def finetune(tr, va, y_tr, y_va, seed, cfg=None, name=C.TRANSFORMER_NAME, log=print):
    from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
    cfg = {**C.TRANSFORMER_CFG, **(cfg or {})}
    C.set_seed(seed)
    model = from_pretrained(AutoModelForSequenceClassification, name, num_labels=2)
    y_t = torch.tensor(y_tr)
    g = torch.Generator().manual_seed(seed)
    batches = _length_buckets(tr[1].sum(1), cfg["batch_size"], g)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = len(batches) * cfg["epochs"]
    sch = get_linear_schedule_with_warmup(opt, int(cfg["warmup_frac"] * steps), steps)
    best_f1, best_state, hist = -1, None, []
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0, tot = time.time(), 0.0
        order = torch.randperm(len(batches), generator=g).tolist()   # shuffle batch order every epoch
        for bi in order:
            b = batches[bi]
            ids, mask, y = tr[0][b], tr[1][b], y_t[b]
            L = int(mask.sum(1).max())
            out = model(input_ids=ids[:, :L], attention_mask=mask[:, :L], labels=y)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad()
            tot += out.loss.item() * len(y)
        p_va = _predict(model, *va)
        f1 = f1_score(y_va, (p_va > 0.5).astype(int), average="macro")
        hist.append({"seed": seed, "epoch": ep, "train_loss": tot / len(y_tr), "val_macro_f1": f1,
                     "sec": time.time() - t0})
        log(f"  seed {seed} epoch {ep}: loss {tot / len(y_tr):.4f} val macro-F1 {f1:.4f} ({time.time() - t0:.0f}s)")
        if f1 > best_f1 + 1e-4:
            best_f1 = f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist


predict_proba = _predict


def predict_texts(model, tok, texts, max_len=C.TRANSFORMER_CFG["max_len"]):
    ids, mask = tokenize(tok, texts, max_len)
    return _predict(model, ids, mask)
