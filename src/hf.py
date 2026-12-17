"""Helpers for loading Hugging Face models at a pinned revision.

Models are loaded by hub id (e.g. "google/flan-t5-base") at the commit pinned in
config.HF_REVISIONS.  If the environment variable CCP_MODEL_DIR is set, a local
mirror <CCP_MODEL_DIR>/<org>__<name> is used instead (identical files, useful on
an offline lab machine).
"""
from __future__ import annotations

import os
from pathlib import Path

from . import config as C


def model_path(name: str) -> str:
    root = os.environ.get("CCP_MODEL_DIR")
    if root:
        p = Path(root) / name.replace("/", "__")
        if p.exists():
            return str(p)
    return name


def from_pretrained(cls, name: str, **kw):
    path = model_path(name)
    if path == name and name in C.HF_REVISIONS:
        kw["revision"] = C.HF_REVISIONS[name]
    return cls.from_pretrained(path, **kw)
