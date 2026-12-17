"""Central configuration for the COMP-441 CCP: Trustworthy Review Intelligence.

Every random seed, path, model name and hyper-parameter that affects a reported
number lives here, so that the notebook can be re-run and the instructor can
change one parameter live during the viva.
"""
from pathlib import Path
import os
import random

import numpy as np

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
CACHE_DIR = ROOT / ".cache"
for _d in (DATA_DIR, OUT_DIR, FIG_DIR, TAB_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
SEED = 42                    # split seed and seed for deterministic models
NEURAL_SEEDS = [42, 43, 44]  # >= 3 seeds for LSTM and transformer (brief, D)


def set_seed(seed: int = SEED) -> None:
    """Fix every random number generator used in the project."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass


# ----------------------------------------------------------------------------
# Data (provenance is recorded in the report, section 2)
# ----------------------------------------------------------------------------
DATASET_REPO = "fancyzhx/amazon_polarity"           # Hugging Face dataset id
DATASET_REVISION = "9d9c45c18f8c3cf1b23a3c27917b60cbf28f3289"   # pinned hub commit (Dec 2026)
DATASET_FILE = "amazon_polarity/test-00000-of-00001.parquet"  # original 400k test split
N_SAMPLE = 4000            # reproducible subset (brief recommends 2,000-5,000)
SPLIT_FRACS = (0.8, 0.1, 0.1)
LABEL_NAMES = {0: "negative", 1: "positive"}
LABEL_IDS = {v: k for k, v in LABEL_NAMES.items()}

# ----------------------------------------------------------------------------
# Pre-trained resources (all loaded from Hugging Face, see report section 3)
# ----------------------------------------------------------------------------
TRANSFORMER_NAME = "google/electra-small-discriminator"   # Apache-2.0
GENERATOR_NAME = "google/flan-t5-base"                    # Apache-2.0
# GloVe 6B (Wikipedia 2014 + Gigaword 5, 400k words, 300-d), Pennington et al. 2014,
# PDDL licence; mirrored on the HF hub as a plain PyTorch tensor + vocab list.
GLOVE_REPO = "sentence-transformers/average_word_embeddings_glove.6B.300d"
GLOVE_DIM = 300
GLOVE_TOP_N = 50000        # most frequent GloVe words kept for nearest-neighbour search
GLOVE_MAX_WORDS = 200000   # only the 200k most frequent GloVe words are ever used (memory budget)
SPACY_MODEL = "en_core_web_sm"                            # MIT
# pinned hub commits so that every run downloads byte-identical weights
HF_REVISIONS = {
    "google/electra-small-discriminator": "fa8239aadc095e9164941d05878b98afe9b953c3",
    "google/flan-t5-base": "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
    "sentence-transformers/average_word_embeddings_glove.6B.300d": "e5e8fec6971be8960cfaa853a77a6ddc62a265d7",
}

# ----------------------------------------------------------------------------
# Hyper-parameters (tuned on the validation split only)
# ----------------------------------------------------------------------------
LSTM_CFG = dict(max_len=200, min_freq=2, hidden=96, dropout=0.3, lr=2e-3,
                batch_size=64, max_epochs=5, patience=1)
TRANSFORMER_CFG = dict(max_len=128, lr=2e-4, batch_size=32, epochs=2,
                       weight_decay=0.01, warmup_frac=0.1)
NGRAM_CFG = dict(order=3, min_freq=2, discount=0.75)
RAG_CFG = dict(k=5)

# Compute budget: the full notebook must finish in <= 60 minutes on one
# lab / free-tier machine (CPU is enough).  Threads are capped for fairness.
TORCH_THREADS = int(os.environ.get("CCP_TORCH_THREADS", "0")) or None

# Smoke-test mode (CCP_SMOKE=1): one seed, one epoch - only for checking that the
# code runs; never used for reported numbers.
SMOKE = os.environ.get("CCP_SMOKE") == "1"
if SMOKE:
    NEURAL_SEEDS = [42]
    LSTM_CFG["max_epochs"] = 1
    TRANSFORMER_CFG["epochs"] = 1
