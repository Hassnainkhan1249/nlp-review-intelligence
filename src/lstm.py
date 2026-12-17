"""Bidirectional LSTM sentiment classifier initialised with GloVe vectors.

Architecture: Embedding(300, GloVe init, fine-tuned) -> BiLSTM(96 per
direction) -> [mean-pool ; max-pool] over valid time steps -> dropout -> linear.
Model selection: the epoch with the best validation macro-F1 (early stopping
with patience 1, at most 5 epochs - chosen to fit the CPU budget).  The test split is never touched during training.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from . import config as C

PAD, UNK = "<pad>", "<unk>"


def build_vocab(token_lists, min_freq: int = 2) -> list[str]:
    freq = Counter(t for toks in token_lists for t in toks)
    return [PAD, UNK] + sorted(w for w, c in freq.items() if c >= min_freq)


def encode(token_lists, stoi: dict, max_len: int):
    ids = np.zeros((len(token_lists), max_len), dtype=np.int64)
    lens = np.zeros(len(token_lists), dtype=np.int64)
    for i, toks in enumerate(token_lists):
        seq = [stoi.get(t, 1) for t in toks][:max_len] or [1]
        ids[i, : len(seq)] = seq
        lens[i] = len(seq)
    return torch.from_numpy(ids), torch.from_numpy(lens)


class BiLSTM(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden, dropout, emb_matrix=None):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        if emb_matrix is not None:
            self.emb.weight.data.copy_(torch.from_numpy(emb_matrix))
        self.drop_e = nn.Dropout(0.2)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(4 * hidden, 2)

    def forward(self, ids, lens):
        x = self.drop_e(self.emb(ids))
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=ids.size(1))
        mask = (torch.arange(ids.size(1))[None, :] < lens[:, None]).unsqueeze(-1).float()
        mean = (h * mask).sum(1) / lens[:, None].float()
        mx = (h + (mask - 1) * 1e4).max(1).values
        return self.out(self.drop(torch.cat([mean, mx], dim=1)))


def _predict(model, ids, lens, bs=256):
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            probs.append(torch.softmax(model(ids[i:i + bs], lens[i:i + bs]), -1)[:, 1])
    return torch.cat(probs).numpy()


def train_lstm(tr, va, y_tr, y_va, itos, emb_matrix, seed, cfg=None, log=print):
    """tr/va are (ids, lens) tensors.  Returns best model, history, val probs."""
    cfg = {**C.LSTM_CFG, **(cfg or {})}
    C.set_seed(seed)
    model = BiLSTM(len(itos), emb_matrix.shape[1] if emb_matrix is not None else 300,
                   cfg["hidden"], cfg["dropout"], emb_matrix)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    lossf = nn.CrossEntropyLoss()
    y_tr_t = torch.tensor(y_tr)
    g = torch.Generator().manual_seed(seed)
    best_f1, best_state, wait, hist = -1, None, 0, []
    for ep in range(1, cfg["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(y_tr), generator=g)
        tot = 0.0
        for i in range(0, len(perm), cfg["batch_size"]):
            b = perm[i:i + cfg["batch_size"]]
            opt.zero_grad()
            loss = lossf(model(tr[0][b], tr[1][b]), y_tr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        p_va = _predict(model, *va)
        f1 = f1_score(y_va, (p_va > 0.5).astype(int), average="macro")
        hist.append({"seed": seed, "epoch": ep, "train_loss": tot / len(y_tr), "val_macro_f1": f1,
                     "sec": time.time() - t0})
        log(f"  seed {seed} epoch {ep}: loss {tot / len(y_tr):.4f} val macro-F1 {f1:.4f} ({time.time() - t0:.0f}s)")
        if f1 > best_f1 + 1e-4:
            best_f1, wait = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, hist


predict_proba = _predict
