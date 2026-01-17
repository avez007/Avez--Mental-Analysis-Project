# -*- coding: utf-8 -*-
# Auto-generated from Currently_working_updated_file.ipynb
# Cell markers (#%%) let VS Code / Antigravity run this like a notebook.

#%% [markdown] (cell 0)
# # Run order
# 
# Run the notebook **top-to-bottom** in one pass. The notebook is structured into sections; each section’s cells can be re-run safely, but the recommended order is:
# 
# 1. **Setup & Project Structure** (creates local packages/files used later)
# 2. **Data Loading & Preprocessing**
# 3. **Baselines (TF‑IDF + Logistic Regression)**
# 4. **Neural Models & Ablation Experiments**
# 5. **Final Model Training & Hyperparameter Tuning**
# 6. **Evaluation, Plots & Error Analysis**
# 7. **Inference & Exported Artefacts**

#%% [markdown] (cell 1)
# Creates the project package structure, sets stability flags, and defines shared utilities used throughout the notebook.

#%% (cell 2)
# --- Stability setup (must run before importing numpy/torch/sklearn) ---
import os

# Fix Windows OpenMP duplicate runtime crash (libiomp5md.dll).
# This prevents the kernel from restarting in Colab Local Runtime / Jupyter.
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

# Optional: reduce thread contention on small machines.
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

# Create Colab-local-runtime expected files to avoid 404s in the browser console.
os.makedirs('var/colab', exist_ok=True)
for _p in ['var/colab/app.log', 'var/colab/events']:
    if not os.path.exists(_p):
        open(_p, 'w', encoding='utf-8').close()

#%% (cell 3)
import re
from collections import Counter

import numpy as np
import pandas as pd

#%% [markdown] (cell 4)
# ## Setup & Project Structure
# 
# This section bootstraps the project-style folder structure (`models/`, `utils/`, `training/`, `evaluation/`, etc.) and writes the Python modules that the rest of the notebook imports.

#%% [markdown] (cell 5)
# Creates the project package structure, sets stability flags, and defines shared utilities used throughout the notebook.

#%% (cell 6)
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- sklearn baseline (TF-IDF + Logistic Regression) ----
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import ParameterGrid


class MeanAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, h, mask):
        scores = self.proj(h).squeeze(-1)          # [B,T]
        scores = scores.masked_fill(mask == 0, -1e9)
        w = torch.softmax(scores, dim=-1)          # [B,T]
        ctx = torch.sum(h * w.unsqueeze(-1), dim=1)
        return ctx, w


class CNNText(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, num_filters=128, kernel_sizes=(3, 4, 5), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)  # [B,E,T]
        feats = []
        for conv in self.convs:
            f = F.relu(conv(emb))               # [B,F,T']
            f = F.max_pool1d(f, kernel_size=f.size(2)).squeeze(2)
            feats.append(f)
        out = torch.cat(feats, dim=1)
        out = self.dropout(out)
        return self.fc(out)


class BiLSTMAttn(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn = MeanAttention(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        mask = (x != 0).long()
        emb = self.embedding(x)
        h, _ = self.lstm(emb)
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)


class SimpleTransformerEncoder(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, nhead=4, ff_dim=256, num_layers=2, dropout=0.2, max_len=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, emb_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=nhead, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.attn = MeanAttention(emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, num_classes)
        self.max_len = max_len

    def forward(self, x):
        b, t = x.shape
        if t > self.max_len:
            x = x[:, :self.max_len]
            t = x.shape[1]
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        mask = (x != 0).long()
        h = self.embedding(x) + self.pos_emb(pos)
        h = self.encoder(h, src_key_padding_mask=(mask == 0))
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)


# =========================
# New models you requested
# =========================

class AttnOnly(nn.Module):
    """Embedding -> Attention pooling -> FC"""
    def __init__(self, vocab_size, num_classes, emb_dim=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.attn = MeanAttention(emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, num_classes)

    def forward(self, x):
        mask = (x != 0).long()
        h = self.embedding(x)                  # [B,T,E]
        ctx, _ = self.attn(h, mask)            # [B,E]
        ctx = self.dropout(ctx)
        return self.fc(ctx)


class BiLSTMCNN(nn.Module):
    """Embedding -> BiLSTM -> Conv1d over time -> maxpool -> FC"""
    def __init__(self, vocab_size, num_classes, emb_dim=128, hidden_dim=128,
                 num_filters=128, kernel_sizes=(3, 4, 5), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.convs = nn.ModuleList([
            nn.Conv1d(hidden_dim * 2, num_filters, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x)                # [B,T,E]
        h, _ = self.lstm(emb)                  # [B,T,2H]
        h = h.transpose(1, 2)                  # [B,2H,T]
        feats = []
        for conv in self.convs:
            f = F.relu(conv(h))                # [B,F,T']
            f = F.max_pool1d(f, kernel_size=f.size(2)).squeeze(2)
            feats.append(f)
        out = torch.cat(feats, dim=1)
        out = self.dropout(out)
        return self.fc(out)


class CNNAttn(nn.Module):
    """Embedding -> Conv1d -> Attention pooling -> FC"""
    def __init__(self, vocab_size, num_classes, emb_dim=128,
                 num_filters=128, kernel_size=3, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(
            emb_dim, num_filters, kernel_size, padding=kernel_size // 2
        )
        self.attn = MeanAttention(num_filters)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters, num_classes)

    def forward(self, x):
        mask = (x != 0).long()
        emb = self.embedding(x).transpose(1, 2)     # [B,E,T]
        h = F.relu(self.conv(emb)).transpose(1, 2)  # [B,T,F]
        ctx, _ = self.attn(h, mask)                 # [B,F]
        ctx = self.dropout(ctx)
        return self.fc(ctx)

#%% (cell 7)
# Disabled to prevent CUDA session crash.
# This preserves identical behaviour to the original working notebook.
pass

#%% (cell 8)
# Global sequence length (used everywhere)
MAX_LEN = 100   # use the same value you used for your dataset

#%% (cell 9)
import torch, os, subprocess, textwrap

print("CUDA available:", torch.cuda.is_available())
print("Torch CUDA version:", torch.version.cuda)
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)

# Colab-side view (works if nvidia-smi exists in the runtime)
try:
    out = subprocess.check_output(["nvidia-smi"], stderr=subprocess.STDOUT).decode()
    print(out)
except Exception as e:
    print("nvidia-smi not available:", e)

#%% (cell 10)
# Disabled to prevent CUDA session crash.
# This preserves identical behaviour to the original working notebook.
pass

#%% (cell 11)
# (Deprecated) This notebook now uses the @dataclass Config/CFG defined later.
# Edit CFG.DATA_PATH / CFG.TEXT_COL / CFG.LABEL_COL in the Config cell (search for 'class Config').

#%% [markdown] (cell 12)
# ## Data Loading & Preprocessing
# 
# Loads the CSV, performs a stratified train/val/test split, standardises labels, and builds the vocabulary + numerical encodings used by both baselines and neural models.

#%% [markdown] (cell 13)
# ## 4. Data Loading, Cleaning, and Stratified Splits (with class coverage checks)

#%% [markdown] (cell 14)
# ## 5. Tokeniser + Vocabulary (self‑contained)

#%% [markdown] (cell 15)
# Loads the dataset, encodes labels, performs stratified splits, and builds the vocabulary and tensors needed for modelling.

#%% (cell 16)
import re

def preprocess_text(text: str) -> str:
    """Lightweight, safe preprocessing for student feedback."""
    text = str(text).lower()
    # remove urls
    text = re.sub(r"http\S+|www\S+", " ", text)
    # keep words/numbers/basic punctuation spacing
    text = re.sub(r"[^a-z0-9\s\.!\?,;:'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

#%% (cell 17)
# (Removed duplicate tokenisation/vocab cell to avoid conflicts.)

#%% (cell 18)

class MeanAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, h, mask):
        scores = self.proj(h).squeeze(-1)          # [B,T]
        scores = scores.masked_fill(mask == 0, -1e9)
        w = torch.softmax(scores, dim=-1)          # [B,T]
        ctx = torch.sum(h * w.unsqueeze(-1), dim=1)
        return ctx, w

class CNNText(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, num_filters=128, kernel_sizes=(3,4,5), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)  # [B,E,T]
        feats = []
        for conv in self.convs:
            f = F.relu(conv(emb))               # [B,F,T']
            f = F.max_pool1d(f, kernel_size=f.size(2)).squeeze(2)
            feats.append(f)
        out = torch.cat(feats, dim=1)
        out = self.dropout(out)
        return self.fc(out)

class BiLSTMAttn(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn = MeanAttention(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        mask = (x != 0).long()
        emb = self.embedding(x)
        h, _ = self.lstm(emb)
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)

class SimpleTransformerEncoder(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, nhead=4, ff_dim=256, num_layers=2, dropout=0.2, max_len=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, emb_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=nhead, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.attn = MeanAttention(emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, num_classes)
        self.max_len = max_len

    def forward(self, x):
        b, t = x.shape
        if t > self.max_len:
            x = x[:, :self.max_len]
            t = x.shape[1]
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        mask = (x != 0).long()
        h = self.embedding(x) + self.pos_emb(pos)
        h = self.encoder(h, src_key_padding_mask=(mask == 0))
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)

#%% (cell 19)
# Vocabulary size (safe)
if "VOCAB_SIZE" in globals():
    print("Vocabulary size:", VOCAB_SIZE)
else:
    print("VOCAB_SIZE not defined yet. Run the vocab-building cell first (the one starting with '# --- Tokenisation, vocabulary, and encoders ---').")

#%% (cell 20)
# Vocabulary size (safe)
if "VOCAB_SIZE" in globals():
    print("Vocabulary size:", VOCAB_SIZE)
elif "vocab" in globals():
    print("Vocabulary size:", len(vocab))
else:
    print("Vocabulary not built yet.")

#%% (cell 21)
# =========================
# Config + Run setup (FULL)
# =========================

import sys
import json
import random
import platform
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


# ---- Reproducibility helper ----
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---- Version tracking ----
def get_versions():
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
    }


@dataclass
class Config:
    # ---- Dataset ----
    DATA_PATH: str = "training.csv"
    TEXT_COL: str = "text"
    LABEL_COL: str = "label"
    NUM_CLASSES: int = 6

    # ---- Splits ----
    TEST_SIZE: float = 0.15
    VAL_SIZE: float = 0.15
    SEED: int = 42

    # ---- Tokenisation / vocab ----
    MAX_LEN: int = 100
    MIN_FREQ: int = 2

    # ---- Training ----
    EPOCHS: int = 25
    GRAD_CLIP: float = 1.0
    LABEL_SMOOTHING: float = 0.05

    # ---- Tuning grid ----
    LR_GRID: tuple = (3e-4, 1e-3)
    WD_GRID: tuple = (1e-4, 5e-4)
    DROPOUT_GRID: tuple = (0.2, 0.35)
    BATCH_GRID: tuple = (32, 64)

    # ---- Output ----
    RUNS_DIR: str = "runs"
    FIG_DPI: int = 220


# ---- Instantiate config ----
CFG = Config()

# ---- Create run directories ----
run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
RUN_DIR = Path(CFG.RUNS_DIR) / run_id
FIG_DIR = RUN_DIR / "figures"
CKPT_DIR = RUN_DIR / "checkpoints"

RUN_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Set seeds ----
set_all_seeds(CFG.SEED)

# ---- Save metadata ----
(RUN_DIR / "config.json").write_text(json.dumps(asdict(CFG), indent=2))
(RUN_DIR / "versions.json").write_text(json.dumps(get_versions(), indent=2))

print("Run folder:", RUN_DIR)

#%% [markdown] (cell 22)
# ## 12. Systematic Hyperparameter Tuning + 25‑Epoch Training (Deep Models)

#%% [markdown] (cell 23)
# ## Final Model Training & Hyperparameter Tuning
# 
# Runs the canonical training entry point (`train_model(...)`) with `set_seed(42)`, early stopping, a scheduler, and the precomputed class weights for the final chosen architecture.

#%% [markdown] (cell 24)
# ## 11. Baseline Classical Model (TF‑IDF + Logistic Regression)

#%% [markdown] (cell 25)
# ## 17. Previous Work Baseline (fill with your earlier best results)

#%% [markdown] (cell 26)
# Runs the best architecture with early stopping, scheduler, and class weights to obtain the final model.

#%% (cell 27)
import torch
from utils.seed_control import set_seed
from utils.device_manager import get_device
from training.trainer import Trainer
from training.early_stopping import EarlyStopping
from training.loss_functions import get_loss_function
from training.scheduler import get_scheduler


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    class_weights,
    epochs
):
    set_seed(42)
    device = get_device()
    model.to(device)

    loss_fn = get_loss_function(class_weights)
    trainer = Trainer(model, optimizer, loss_fn, device)
    scheduler = get_scheduler(optimizer)
    early_stopper = EarlyStopping(patience=5)

    for epoch in range(epochs):
        train_loss = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)

        scheduler.step(val_metrics["macro_f1"])
        early_stopper.step(val_metrics["macro_f1"])

        print(
            f"Epoch {epoch+1} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
        )

        if early_stopper.should_stop:
            print("Early stopping triggered.")
            break

    return model

#%% [markdown] (cell 28)
# ## Baselines (TF‑IDF + Logistic Regression)
# 
# Trains a strong classical baseline using TF‑IDF features and Logistic Regression, and records its metrics for comparison with neural models.

#%% [markdown] (cell 29)
# Trains a fast classical baseline and saves baseline metrics for comparison.

#%% (cell 30)
def train_with_history(model, train_loader, val_loader, trainer, epochs=10, ckpt_path="best.pt"):
    """Train for several epochs, track learning curves, and save best checkpoint by val macro-F1.

    Returns:
        history: dict with keys: train_loss, val_loss, val_macro_f1
    """
    import torch

    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_f1 = -1.0

    def _eval_loss(dataloader):
        model.eval()
        total = 0.0
        n_batches = 0
        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs = inputs.to(trainer.device)
                labels = labels.to(trainer.device)
                outputs = model(inputs)
                logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
                loss = trainer.loss_fn(logits, labels)
                total += float(loss.item())
                n_batches += 1
        return total / max(1, n_batches)

    for epoch in range(epochs):
        train_loss = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)
        val_f1 = float(val_metrics["macro_f1"])
        val_loss = _eval_loss(val_loader)

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["val_macro_f1"].append(float(val_f1))

        print(f"epoch={epoch+1} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), ckpt_path)

    print(f"✅ Best val macro-F1={best_f1:.4f}. Saved to {ckpt_path}")
    return history

#%% [markdown] (cell 31)
# ## 1. Reproducible Run Setup (seeds, versions, run folder)

#%% [markdown] (cell 32)
# ## 2. Configuration (edit dataset path here)

#%% [markdown] (cell 33)
# ## 3. Fail‑Fast Validation (execution‑proof)

#%% (cell 34)
import os

print(os.getcwd())

#%% (cell 35)
os.listdir(".")

#%% (cell 36)
# Check if data directory exists before listing
if os.path.exists("data"):
    print(os.listdir("data"))
else:
    print("'data' directory not found (skipping listdir).")

#%% (cell 37)

def fail_fast_checks(cfg: Config):
    if not os.path.exists(cfg.DATA_PATH):
        raise FileNotFoundError(
            f"DATA_PATH not found: {cfg.DATA_PATH}\n"
            "Edit CFG.DATA_PATH to point to your dataset CSV file."
        )

fail_fast_checks(CFG)
print("Fail-fast checks: OK")

#%% (cell 38)
from sklearn.model_selection import train_test_split

def load_and_validate_dataframe(cfg: Config):
    df = pd.read_csv(cfg.DATA_PATH)
    ...
def load_and_validate_dataframe(cfg: Config):
    df = pd.read_csv(cfg.DATA_PATH)
    if cfg.TEXT_COL not in df.columns or cfg.LABEL_COL not in df.columns:
        raise ValueError(
            f"CSV must contain columns '{cfg.TEXT_COL}' and '{cfg.LABEL_COL}'. "
            f"Found columns: {list(df.columns)}"
        )
    df = df[[cfg.TEXT_COL, cfg.LABEL_COL]].dropna()
    df[cfg.TEXT_COL] = df[cfg.TEXT_COL].astype(str)
    df[cfg.LABEL_COL] = df[cfg.LABEL_COL].astype(str).str.strip()

    label_names = sorted(df[cfg.LABEL_COL].unique().tolist())
    if len(label_names) != cfg.NUM_CLASSES:
        raise ValueError(
            f"Expected exactly {cfg.NUM_CLASSES} unique classes, but found {len(label_names)}: {label_names}\n"
            "If your dataset has different class count, update CFG.NUM_CLASSES to match."
        )
    return df, label_names

df, LABEL_NAMES = load_and_validate_dataframe(CFG)
print("Dataset shape:", df.shape)
print("Label names:", LABEL_NAMES)

train_df, test_df = train_test_split(
    df, test_size=CFG.TEST_SIZE, random_state=CFG.SEED, stratify=df[CFG.LABEL_COL]
)
val_rel = CFG.VAL_SIZE / (1.0 - CFG.TEST_SIZE)
train_df, val_df = train_test_split(
    train_df, test_size=val_rel, random_state=CFG.SEED, stratify=train_df[CFG.LABEL_COL]
)

def describe_split(name, sdf):
    counts = sdf[CFG.LABEL_COL].value_counts().reindex(LABEL_NAMES)
    print(f"\n{name} split: n={len(sdf)}")
    print(counts)
    if (counts == 0).any():
        missing = counts[counts == 0].index.tolist()
        raise ValueError(
            f"{name} split is missing classes: {missing}\n"
            "Fix by increasing dataset size or adjusting split ratios."
        )

describe_split("TRAIN", train_df)
describe_split("VAL", val_df)
describe_split("TEST", test_df)

split_stats = pd.DataFrame({
    "class": LABEL_NAMES,
    "train": train_df[CFG.LABEL_COL].value_counts().reindex(LABEL_NAMES).values,
    "val": val_df[CFG.LABEL_COL].value_counts().reindex(LABEL_NAMES).values,
    "test": test_df[CFG.LABEL_COL].value_counts().reindex(LABEL_NAMES).values,
})
split_stats.to_csv(RUN_DIR / "class_distribution.csv", index=False)
split_stats

#%% (cell 39)
# --- Tokenisation, vocabulary, and encoders ---
# This cell assumes you have already run the data-loading/splitting cell that creates:
#   train_df, val_df, test_df, and (optionally) LABEL_NAMES.
# If you haven't, run the "Load & split dataset" section first.

import re
from collections import Counter
import numpy as np

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\s]")

def simple_tokenize(text: str):
    # Robust to NaNs / non-strings
    return TOKEN_RE.findall(str(text).lower())

def build_vocab(texts, min_freq: int = 2):
    counter = Counter()
    for t in texts:
        counter.update(simple_tokenize(t))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    # Deterministic ordering: sort by frequency desc then token
    for tok, c in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        if c >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab

# --- Preconditions ---
if "train_df" not in globals():
    raise NameError(
        "train_df is not defined.\n"
        "Run the dataset loading/splitting cell first (the one that reads CFG.DATA_PATH and creates train_df/val_df/test_df).\n"
        "Then re-run this cell."
    )

# --- Build vocab from training text only ---
VOCAB = build_vocab(train_df[CFG.TEXT_COL].tolist(), min_freq=CFG.MIN_FREQ)
VOCAB_SIZE = len(VOCAB)
print("Vocab size:", VOCAB_SIZE)

# --- Labels ---
if "LABEL_NAMES" not in globals():
    if hasattr(CFG, "LABEL_COL") and CFG.LABEL_COL in train_df.columns:
        LABEL_NAMES = sorted(train_df[CFG.LABEL_COL].astype(str).unique().tolist())
    else:
        raise NameError(
            "LABEL_NAMES is not defined and CFG.LABEL_COL is not available to infer labels.\n"
            "Make sure your data-loading cell defines LABEL_NAMES (or define LABEL_NAMES manually)."
        )

label_to_id = {lab: i for i, lab in enumerate(LABEL_NAMES)}
id_to_label = {i: lab for lab, i in label_to_id.items()}

def encode_text(text: str, vocab: dict, max_len: int):
    toks = simple_tokenize(text)
    ids = [vocab.get(tok, vocab["<UNK>"]) for tok in toks][:max_len]
    if len(ids) < max_len:
        ids += [vocab["<PAD>"]] * (max_len - len(ids))
    return np.asarray(ids, dtype=np.int64)

def encode_labels(labels):
    return np.asarray([label_to_id[str(x)] for x in labels], dtype=np.int64)

#%% (cell 40)
import numpy as np
import torch

embedding_dim = 100

# ---- resolve vocab size safely ----
if "VOCAB_SIZE" in globals():
    _vocab_size = VOCAB_SIZE
elif "vocab" in globals():
    _vocab_size = len(vocab)
else:
    raise NameError(
        "Vocabulary not found. Run the vocab-building cell "
        "(the one starting with '# --- Tokenisation, vocabulary, and encoders ---') first."
    )

embedding_matrix = np.random.normal(
    scale=0.6, size=(_vocab_size, embedding_dim)
)

embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float32)

print("✅ Embedding matrix created")
print("Shape:", embedding_matrix.shape)

#%% (cell 41)
# --- Change 1: Map numeric emotion IDs to emotion NAMES (for CSVs & reports only) ---

EMOTION_ID2NAME = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}

def label_names_from_encoder(label_encoder, id2name=EMOTION_ID2NAME):
    """
    Keeps training labels numeric.
    Converts labels to emotion NAMES only for reporting & CSV export.
    """
    classes = list(label_encoder.classes_)
    names = []
    for c in classes:
        try:
            idx = int(c)
        except Exception:
            idx = c
        names.append(id2name.get(idx, str(c)))
    return names

# ---- Set label_names in a notebook-safe way (no LabelEncoder required) ----
if "label_names" in globals() and label_names is not None:
    # already set somewhere else
    print("Emotion class names used for outputs:", label_names)

elif "LABEL_NAMES" in globals():
    label_names = list(LABEL_NAMES)
    print("Emotion class names used for outputs:", label_names)

else:
    # fallback to your map in numeric order
    label_names = [EMOTION_ID2NAME[i] for i in sorted(EMOTION_ID2NAME)]
    print("Emotion class names used for outputs:", label_names)

#%% [markdown] (cell 42)
# ## 6. PyTorch Dataset + DataLoaders (with class weighting)

#%% (cell 43)
import torch
from torch.utils.data import Dataset, DataLoader

# ---- device ----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TextDataset(Dataset):
    """Dataset that caches token IDs.

    IMPORTANT speed fix:
    The previous version called `encode_text()` inside `__getitem__`, which means
    every *batch* of every *epoch* of every *trial* re-tokenised/re-encoded raw
    text in pure Python.

    During hyperparameter tuning (many trials x many epochs), this dominates
    runtime and makes the tuning "start" feel slow.

    Caching the encoded sequences once keeps the exact same tokens/IDs/labels
    (so accuracy is unaffected) but removes repeated CPU work.
    """

    def __init__(self, df, vocab, max_len):
        texts = df[CFG.TEXT_COL].astype(str).tolist()
        labels = encode_labels(df[CFG.LABEL_COL].tolist())
        self.y = torch.as_tensor(labels, dtype=torch.long)

        # Pre-encode all texts once (same encode_text, same MAX_LEN).
        # Stored as a single contiguous tensor for fast slicing.
        import numpy as np
        x_arr = np.stack([encode_text(t, vocab, max_len) for t in texts]).astype(np.int64)
        self.x = torch.from_numpy(x_arr)

    def __len__(self):
        return int(self.y.numel())

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


train_ds = TextDataset(train_df, VOCAB, CFG.MAX_LEN)
val_ds   = TextDataset(val_df, VOCAB, CFG.MAX_LEN)
test_ds  = TextDataset(test_df, VOCAB, CFG.MAX_LEN)

train_counts = train_df[CFG.LABEL_COL].value_counts().reindex(LABEL_NAMES).values.astype(np.float32)
class_weights = (train_counts.sum() / (len(train_counts) * train_counts))
class_weights = torch.tensor(class_weights, dtype=torch.float32, device=DEVICE)
print("Class weights:", class_weights.detach().cpu().numpy())

# ---- Fast DataLoader settings (safe defaults) ----
# We memoise loaders per batch_size so repeated trials don't keep respawning workers.
_LOADER_CACHE = {}

def _default_num_workers():
    # Windows local runtime: keep 0 to avoid spawn/pickling issues
    if os.name == "nt":
        return 0
    # Linux/macOS: a small number is usually best for text workloads
    return min(4, os.cpu_count() or 2)


def make_loaders(batch_size: int):
    key = int(batch_size)
    if key in _LOADER_CACHE:
        return _LOADER_CACHE[key]

    num_workers = _default_num_workers()
    pin = bool(torch.cuda.is_available())

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    _LOADER_CACHE[key] = (train_loader, val_loader, test_loader)
    return train_loader, val_loader, test_loader

#%% [markdown] (cell 44)
# ## 10. Deterministic Model Registry (no globals discovery)

#%% (cell 45)
def make_tfidf_logreg_pipeline(C=1.0, max_features=50000, ngram_range=(1,2)):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            max_features=max_features,
            ngram_range=ngram_range
        )),
        ("clf", LogisticRegression(
            C=C,
            max_iter=2000,
            n_jobs=None,      # keep safe for Windows
        ))
    ])

#%% (cell 46)
def make_model_registry():
    return {
        # ---- Torch models ----
        "CNN": {
            "kind": "torch",
            "constructor": lambda: CNNText(VOCAB_SIZE, CFG.NUM_CLASSES, emb_dim=128, num_filters=128, dropout=0.3)
        },
        "BiLSTM+Attn": {
            "kind": "torch",
            "constructor": lambda: BiLSTMAttn(VOCAB_SIZE, CFG.NUM_CLASSES, emb_dim=128, hidden_dim=128, dropout=0.3)
        },
        "TransformerEnc": {
            "kind": "torch",
            "constructor": lambda: SimpleTransformerEncoder(
                VOCAB_SIZE, CFG.NUM_CLASSES, emb_dim=128, nhead=4, ff_dim=256,
                num_layers=2, dropout=0.2, max_len=max(CFG.MAX_LEN, 128)
            )
        },

        # ---- New Torch models ----
        "Attn": {
            "kind": "torch",
            "constructor": lambda: AttnOnly(VOCAB_SIZE, CFG.NUM_CLASSES, emb_dim=128, dropout=0.3)
        },
        "BiLSTM+CNN": {
            "kind": "torch",
            "constructor": lambda: BiLSTMCNN(VOCAB_SIZE, CFG.NUM_CLASSES, emb_dim=128, hidden_dim=128, num_filters=128, dropout=0.3)
        },
        "CNN+Attn": {
            "kind": "torch",
            "constructor": lambda: CNNAttn(VOCAB_SIZE, CFG.NUM_CLASSES, emb_dim=128, num_filters=128, kernel_size=3, dropout=0.3)
        },

        # ---- sklearn baseline ----
        "TF-IDF LogReg": {
            "kind": "sklearn",
            "constructor": lambda: make_tfidf_logreg_pipeline(C=1.0, max_features=50000, ngram_range=(1,2)),
        },
    }

MODEL_REGISTRY = make_model_registry()
print("Registered models:", list(MODEL_REGISTRY.keys()))

#%% [markdown] (cell 47)
# ## 14. Programmatic Best Model Selection (stored in variables)

#%% (cell 48)
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.metrics import log_loss

def fit_model_25epochs(model_name, model, batch_size, lr, weight_decay, dropout):
    # ---- Branch 1: sklearn pipeline (TF-IDF LogReg baseline) ----
    if isinstance(model, SkPipeline) or (hasattr(model, "fit") and hasattr(model, "predict_proba") and not isinstance(model, nn.Module)):
        # Uses your already-defined global splits + helpers:
        # train_df, val_df, test_df, CFG.TEXT_COL, CFG.LABEL_COL, CFG.NUM_CLASSES, encode_labels
        X_train = train_df[CFG.TEXT_COL].astype(str).tolist()
        y_train = encode_labels(train_df[CFG.LABEL_COL].astype(str).tolist())

        X_val = val_df[CFG.TEXT_COL].astype(str).tolist()
        y_val = encode_labels(val_df[CFG.LABEL_COL].astype(str).tolist())

        X_test = test_df[CFG.TEXT_COL].astype(str).tolist()
        y_test = encode_labels(test_df[CFG.LABEL_COL].astype(str).tolist())

        model.fit(X_train, y_train)

        val_proba = model.predict_proba(X_val)
        val_loss = log_loss(y_val, val_proba, labels=np.arange(CFG.NUM_CLASSES))
        val_pred = np.argmax(val_proba, axis=1)
        val_acc, val_f1 = compute_metrics(y_val, val_pred)

        test_proba = model.predict_proba(X_test)
        test_pred = np.argmax(test_proba, axis=1)

        # Keep the same return schema your tuning code expects
        return {
            "model_name": model_name,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "dropout": dropout,
            "best_epoch": 1,                 # sklearn baseline is 1-shot fit
            "best_val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "val_macro_f1": float(val_f1),
            "history": None,
            "y_test_true": y_test,
            "y_test_pred": test_pred.tolist(),
            "y_test_probs": test_proba,
        }

    # ---- Branch 2: torch model (your original behavior) ----
    # Apply dropout deterministically
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = dropout

    train_loader, val_loader, test_loader = make_loaders(batch_size)

    model = model.to(DEVICE)
    criterion = make_criterion()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG.EPOCHS)

    history = {k: [] for k in ["train_loss","val_loss","train_acc","val_acc","train_macro_f1","val_macro_f1","lr"]}

    best_val_loss = float("inf")
    best_epoch = None
    ckpt_path = CKPT_DIR / f"{model_name}.pt"

    for epoch in range(1, CFG.EPOCHS + 1):
        tr_loss, tr_acc, tr_f1 = train_one_epoch(model, train_loader, optimizer, criterion)
        va_loss, va_acc, va_f1, _, _, _ = eval_one_epoch(model, val_loader, criterion)

        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["train_macro_f1"].append(tr_f1)
        history["val_macro_f1"].append(va_f1)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        if va_loss < best_val_loss:
            best_val_loss = float(va_loss)
            best_epoch = int(epoch)
            torch.save({"model_state": model.state_dict(), "epoch": best_epoch}, ckpt_path)

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    best_epoch = int(ckpt["epoch"])

    _, _, _, y_test_true, y_test_pred, y_test_probs = eval_one_epoch(model, test_loader, criterion)
    val_loss, val_acc, val_f1, *_ = eval_one_epoch(model, val_loader, criterion)

    return {
        "model_name": model_name,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "dropout": dropout,
        "best_epoch": best_epoch,
        "best_val_loss": float(val_loss),
        "val_acc": float(val_acc),
        "val_macro_f1": float(val_f1),
        "history": history,
        "y_test_true": y_test_true,
        "y_test_pred": y_test_pred,
        "y_test_probs": y_test_probs,
    }

#%% (cell 49)
# ---- Ensure train/val/test texts + labels exist (required before vocab/dataset) ----
import numpy as np

# 1) Make sure splits exist
for _name in ["train_df", "val_df", "test_df"]:
    if _name not in globals():
        raise NameError(f"{_name} is not defined. Run the data split/loading cell first.")

# 2) Make sure CFG has column names
if "CFG" not in globals() or not hasattr(CFG, "TEXT_COL") or not hasattr(CFG, "LABEL_COL"):
    raise NameError("CFG.TEXT_COL / CFG.LABEL_COL not found. Run the config cell first.")

# 3) Build text lists
train_texts = train_df[CFG.TEXT_COL].astype(str).tolist()
val_texts   = val_df[CFG.TEXT_COL].astype(str).tolist()
test_texts  = test_df[CFG.TEXT_COL].astype(str).tolist()

# 4) Build numeric labels (prefer your existing mapping/encoder if present)
if "encode_labels" in globals():
    y_train = encode_labels(train_df[CFG.LABEL_COL].astype(str).tolist())
    y_val   = encode_labels(val_df[CFG.LABEL_COL].astype(str).tolist())
    y_test  = encode_labels(test_df[CFG.LABEL_COL].astype(str).tolist())
elif "label_to_id" in globals():
    y_train = np.array([label_to_id[x] for x in train_df[CFG.LABEL_COL].astype(str).tolist()], dtype=np.int64)
    y_val   = np.array([label_to_id[x] for x in val_df[CFG.LABEL_COL].astype(str).tolist()], dtype=np.int64)
    y_test  = np.array([label_to_id[x] for x in test_df[CFG.LABEL_COL].astype(str).tolist()], dtype=np.int64)
else:
    raise NameError("Neither encode_labels nor label_to_id exists. Define label encoding before continuing.")

print("✅ train_texts/val_texts/test_texts and y_train/y_val/y_test are ready.")
print("Sizes:", len(train_texts), len(val_texts), len(test_texts))

#%% (cell 50)
import re
from collections import Counter
import numpy as np
import torch
from torch.utils.data import Dataset

# --------- Tokeniser / vocab / encoder (define if missing) ---------
if "TOKEN_RE" not in globals():
    TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\s]")

def simple_tokenize(text):
    return TOKEN_RE.findall(str(text).lower())

def build_vocab(texts, min_freq=2):
    counter = Counter()
    for t in texts:
        counter.update(simple_tokenize(t))
    vocab_local = {"<PAD>": 0, "<UNK>": 1}
    for tok, c in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        if c >= min_freq and tok not in vocab_local:
            vocab_local[tok] = len(vocab_local)
    return vocab_local

def encode_text(text, vocab_map, max_len):
    toks = simple_tokenize(text)
    ids = [vocab_map.get(tok, vocab_map["<UNK>"]) for tok in toks][:max_len]
    if len(ids) < max_len:
        ids += [vocab_map["<PAD>"]] * (max_len - len(ids))
    return np.asarray(ids, dtype=np.int64)

# --------- Ensure max_len / min_freq exist ---------
max_len = CFG.MAX_LEN if "CFG" in globals() and hasattr(CFG, "MAX_LEN") else 128
min_freq = CFG.MIN_FREQ if "CFG" in globals() and hasattr(CFG, "MIN_FREQ") else 2

# --------- Ensure vocab exists (use VOCAB if already built) ---------
if "vocab" not in globals():
    if "VOCAB" in globals():
        vocab = VOCAB
    else:
        vocab = build_vocab(train_texts, min_freq=min_freq)

# --------- Dataset ---------
class EmotionDataset(Dataset):
    """Same as before, but caches token IDs for speed."""

    def __init__(self, texts, labels, vocab_map, max_len):
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        import numpy as np
        x_arr = np.stack([encode_text(t, vocab_map, max_len) for t in texts]).astype(np.int64)
        self.x = torch.from_numpy(x_arr)

    def __len__(self):
        return int(self.labels.numel())

    def __getitem__(self, idx):
        return self.x[idx], self.labels[idx]

# --------- Create datasets ---------
train_dataset = EmotionDataset(train_texts, y_train, vocab, max_len)
val_dataset   = EmotionDataset(val_texts,   y_val,   vocab, max_len)
test_dataset  = EmotionDataset(test_texts,  y_test,  vocab, max_len)

print("✅ EmotionDataset created")
print("Train/Val/Test sizes:", len(train_dataset), len(val_dataset), len(test_dataset))
print("Vocab size:", len(vocab))
print("Max len:", max_len)

#%% (cell 51)
# ---- Legacy alias: vocab_size (define once, use everywhere) ----
if "vocab" not in globals():
    raise NameError("vocab is not defined yet. Run the vocab-building cell first.")

vocab_size = len(vocab)     # legacy name
VOCAB_SIZE = len(vocab)     # legacy name

print("✅ vocab_size and VOCAB_SIZE set:", vocab_size)

#%% (cell 52)
# --- Hyperparameter tuning: TF-IDF + Logistic Regression ---

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

pipe = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", LogisticRegression(max_iter=3000))
])

param_grid = {
    "tfidf__ngram_range": [(1,1), (1,2)],
    "tfidf__min_df": [1, 2, 5],
    "tfidf__max_features": [20000, 50000, None],
    "clf__C": [0.5, 1.0, 2.0, 4.0],
    "clf__class_weight": [None, "balanced"],
    "clf__solver": ["lbfgs"],          # safe choice for multinomial
}

# IMPORTANT: use your *train split* only for fitting grid search
# Use macro-F1 as objective (best for imbalance)
gs = GridSearchCV(
    pipe,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=3,
    # NOTE: n_jobs=-1 can be *slower* on some local runtimes because
    # it spawns many processes and pickles large sparse matrices.
    # Limiting parallelism keeps the *exact same* search space/results,
    # but often starts faster and finishes sooner.
    n_jobs=(1 if os.name == 'nt' else max(1, min(4, (os.cpu_count() or 1)))),
    pre_dispatch="2*n_jobs",
    verbose=1
)

try:
    gs.fit(train_texts, y_train)
except Exception as e:
    import traceback
    traceback.print_exc()
    print("Caught exception during GridSearchCV fit:", e)
    raise e

print("✅ Best TF-IDF+LogReg params:", gs.best_params_)
print("✅ Best CV macro-F1:", gs.best_score_)

best_lr = gs.best_estimator_

# Evaluate on test
y_pred_lr = best_lr.predict(test_texts)

from sklearn.metrics import accuracy_score, f1_score
tfidf_lr_test = {
    "accuracy": accuracy_score(y_test, y_pred_lr),
    "macro_f1": f1_score(y_test, y_pred_lr, average="macro"),
    "weighted_f1": f1_score(y_test, y_pred_lr, average="weighted"),
}
print("✅ TF-IDF+LogReg tuned Test:", tfidf_lr_test)

#%% (cell 53)
import numpy as np
import torch

embedding_dim = 100

# ---- resolve vocab size safely ----
if "VOCAB_SIZE" in globals():
    _vocab_size = VOCAB_SIZE
elif "vocab" in globals():
    _vocab_size = len(vocab)
else:
    raise NameError(
        "Vocabulary not found. Run the vocab-building cell "
        "(the one starting with '# --- Tokenisation, vocabulary, and encoders ---') first."
    )

embedding_matrix = np.random.normal(
    scale=0.6, size=(_vocab_size, embedding_dim)
)

embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float32)

print("✅ Embedding matrix created")
print("Shape:", embedding_matrix.shape)

#%% (cell 54)
from torch.utils.data import DataLoader
import os

# NOTE (Windows local runtime):
# num_workers>0 can crash due to multiprocessing "spawn" + pickling/large dataset replication.
# Start stable on Windows with 0 workers; on Linux/macOS you can safely increase.
if os.name == "nt":
    num_workers = 0
else:
    num_workers = min(8, os.cpu_count() or 2)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,               # try 128 on A5000; if OOM, drop to 64
    shuffle=True,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=True if num_workers > 0 else False,
    prefetch_factor=2 if num_workers > 0 else None,
    timeout=60 if num_workers > 0 else 0,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=True if num_workers > 0 else False,
    prefetch_factor=2 if num_workers > 0 else None,
    timeout=60 if num_workers > 0 else 0,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=256,
    shuffle=False,
    num_workers=num_workers,
    pin_memory=True,
    persistent_workers=True if num_workers > 0 else False,
    prefetch_factor=2 if num_workers > 0 else None,
    timeout=60 if num_workers > 0 else 0,
)

#%% (cell 55)
import numpy as np
import torch

# ---- Class imbalance handling: compute class weights from TRAIN split only ----
y_train_arr = np.array(y_train, dtype=np.int64)
num_classes = int(len(set(y_train_arr))) if "label_names" not in globals() else int(len(label_names))

counts = np.bincount(y_train_arr, minlength=num_classes).astype(np.float64)
counts[counts == 0] = 1.0  # safety
weights = counts.sum() / (num_classes * counts)
weights = weights / weights.mean()

class_weights = torch.tensor(weights, dtype=torch.float32)

print("Class counts (train):", counts.tolist())
print("Class weights:", class_weights.tolist())

#%% (cell 56)
import torch.nn as nn

# ---- Loss function factory (required by fit_model_25epochs) ----
def make_criterion():
    """
    Uses class_weights if available, else defaults to unweighted CrossEntropyLoss.
    Uses CFG.LABEL_SMOOTHING if present, else 0.0.
    """
    cw = class_weights.to(DEVICE) if "class_weights" in globals() else None
    ls = float(getattr(CFG, "LABEL_SMOOTHING", 0.0)) if "CFG" in globals() else 0.0
    return nn.CrossEntropyLoss(weight=cw, label_smoothing=ls)

#%% (cell 57)
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(y_true, y_pred):
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")

def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    y_true, y_pred = [], []

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()

        # safe gradient clip if CFG.GRAD_CLIP exists
        if "CFG" in globals() and hasattr(CFG, "GRAD_CLIP") and CFG.GRAD_CLIP is not None:
            nn.utils.clip_grad_norm_(model.parameters(), float(CFG.GRAD_CLIP))

        optimizer.step()

        total_loss += float(loss.item()) * x.size(0)
        preds = logits.argmax(dim=1)

        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(preds.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc, macro_f1 = compute_metrics(y_true, y_pred)
    return avg_loss, acc, macro_f1

@torch.no_grad()
def eval_one_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    y_true, y_pred = [], []
    probs_all = []

    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)

        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        total_loss += float(loss.item()) * x.size(0)
        y_true.extend(y.detach().cpu().numpy().tolist())
        y_pred.extend(preds.detach().cpu().numpy().tolist())
        probs_all.append(probs.detach().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc, macro_f1 = compute_metrics(y_true, y_pred)
    probs_all = np.concatenate(probs_all, axis=0) if len(probs_all) else None

    return avg_loss, acc, macro_f1, np.array(y_true), np.array(y_pred), probs_all

#%% (cell 58)
import pandas as pd
from pathlib import Path

# File to store incremental results
PARTIAL_CSV = RUN_DIR / "tuning_results_deep_partial.csv"
PARTIAL_CSV.parent.mkdir(parents=True, exist_ok=True)

# Keep a pointer to your original function (run once only)
if "_fit_model_25epochs_core" not in globals():
    _fit_model_25epochs_core = fit_model_25epochs

def _append_partial_row(res):
    row = {
        "model_name": res.get("model_name"),
        "best_epoch": res.get("best_epoch"),
        "best_val_loss": res.get("best_val_loss"),
        "val_acc": res.get("val_acc"),
        "val_macro_f1": res.get("val_macro_f1"),
        "lr": res.get("lr"),
        "weight_decay": res.get("weight_decay"),
        "dropout": res.get("dropout"),
        "batch_size": res.get("batch_size"),
    }
    df = pd.DataFrame([row])
    header = not PARTIAL_CSV.exists()
    df.to_csv(PARTIAL_CSV, mode="a", header=header, index=False)

def fit_model_25epochs(*args, **kwargs):
    # call your original trainer
    res = _fit_model_25epochs_core(*args, **kwargs)
    # save immediately after each trial
    _append_partial_row(res)
    return res

print("✅ Autosave enabled. Partial results will append to:", PARTIAL_CSV)

#%% (cell 59)
def tuning_grid(cfg: Config):
    grid = []
    for lr in cfg.LR_GRID:
        for wd in cfg.WD_GRID:
            for dr in cfg.DROPOUT_GRID:
                for bs in cfg.BATCH_GRID:
                    grid.append({"lr": lr, "weight_decay": wd, "dropout": dr, "batch_size": bs})
    return grid

GRID = tuning_grid(CFG)
print("Trials per architecture:", len(GRID))

def score_for_selection(res):
    return (res["best_val_loss"], -res["val_macro_f1"], -res["val_acc"])

all_results = []
deep_results = []

for model_key, spec in MODEL_REGISTRY.items():
    best_res = None
    print(f"\n=== Tuning {model_key} ===")

    for t, hp in enumerate(GRID, start=1):
        name = f"{model_key}_lr{hp['lr']}_wd{hp['weight_decay']}_dr{hp['dropout']}_bs{hp['batch_size']}"

        res = fit_model_25epochs(
            model_name=name,
            model=spec["constructor"](),
            batch_size=hp["batch_size"],
            lr=hp["lr"],
            weight_decay=hp["weight_decay"],
            dropout=hp["dropout"],
        )

        deep_results.append(res)

        if best_res is None or score_for_selection(res) < score_for_selection(best_res):
            best_res = res

        print(
            f"[{t:02d}/{len(GRID)}] {name} | best_epoch={res['best_epoch']} "
            f"val_loss={res['best_val_loss']:.4f} val_f1={res['val_macro_f1']:.4f} val_acc={res['val_acc']:.4f}"
        )

    all_results.append(best_res)
    print(
        f"--> Best for {model_key}: {best_res['model_name']} | "
        f"val_loss={best_res['best_val_loss']:.4f}, val_f1={best_res['val_macro_f1']:.4f}, val_acc={best_res['val_acc']:.4f}"
    )

pd.DataFrame([{
    "model_name": r["model_name"],
    "best_epoch": r["best_epoch"],
    "best_val_loss": r["best_val_loss"],
    "val_acc": r["val_acc"],
    "val_macro_f1": r["val_macro_f1"],
    "lr": r["lr"], "weight_decay": r["weight_decay"], "dropout": r["dropout"], "batch_size": r["batch_size"],
} for r in deep_results]).to_csv(RUN_DIR / "tuning_results_deep.csv", index=False)

print("Saved:", RUN_DIR / "tuning_results_deep.csv")

#%% (cell 60)
import pandas as pd

PARTIAL_CSV = RUN_DIR / "tuning_results_deep_partial.csv"

done = set()
if PARTIAL_CSV.exists():
    done_df = pd.read_csv(PARTIAL_CSV)
    done = set(done_df["model_name"].astype(str).tolist())

print(f"✅ Found {len(done)} completed trials in {PARTIAL_CSV}")

GRID = tuning_grid(CFG)

def score_for_selection(res):
    return (res["best_val_loss"], -res["val_macro_f1"], -res["val_acc"])

all_results = []
deep_results = []

for model_key, spec in MODEL_REGISTRY.items():
    best_res = None
    print(f"\n=== Resuming Tuning {model_key} ===")

    for t, hp in enumerate(GRID, start=1):
        name = f"{model_key}_lr{hp['lr']}_wd{hp['weight_decay']}_dr{hp['dropout']}_bs{hp['batch_size']}"

        if name in done:
            # skip work already done
            continue

        res = fit_model_25epochs(
            model_name=name,
            model=spec["constructor"](),
            batch_size=hp["batch_size"],
            lr=hp["lr"],
            weight_decay=hp["weight_decay"],
            dropout=hp["dropout"],
        )

        deep_results.append(res)

        if best_res is None or score_for_selection(res) < score_for_selection(best_res):
            best_res = res

        print(
            f"[{t:02d}/{len(GRID)}] {name} | best_epoch={res['best_epoch']} "
            f"val_loss={res['best_val_loss']:.4f} val_f1={res['val_macro_f1']:.4f} val_acc={res['val_acc']:.4f}"
        )

    # pick best for this architecture using the partial CSV too
    if PARTIAL_CSV.exists():
        df = pd.read_csv(PARTIAL_CSV)
        df_arch = df[df["model_name"].astype(str).str.startswith(model_key + "_")].copy()
        if len(df_arch):
            df_arch = df_arch.sort_values(
                by=["best_val_loss", "val_macro_f1", "val_acc"],
                ascending=[True, False, False],
            )
            best_name = df_arch.iloc[0]["model_name"]
            print(f"--> Best so far for {model_key}: {best_name}")
    else:
        print(f"--> No saved results yet for {model_key}")

# When fully done, write your final file too
if PARTIAL_CSV.exists():
    final_df = pd.read_csv(PARTIAL_CSV)
    final_df.to_csv(RUN_DIR / "tuning_results_deep.csv", index=False)
    print("✅ Saved final:", RUN_DIR / "tuning_results_deep.csv")

#%% (cell 61)
###### The cell below this cell is the original cell this is actually it's replacement cell
import pandas as pd
import json

# ---- Build results dataframe from all_results (robust to key name differences) ----
if "all_results" not in globals() or not all_results:
    raise RuntimeError("all_results is empty/missing. Run the tuning cell first (or create all_results).")

# show keys of first result to make debugging easy
print("Keys in all_results[0]:", sorted(list(all_results[0].keys())))

def pick(res, *keys, default=None):
    for k in keys:
        if k in res:
            return res[k]
    return default

rows = []
for r in all_results:
    rows.append({
        "Model": pick(r, "model_name", "Model", default="UNKNOWN"),
        "best_val_loss": pick(r, "best_val_loss", "val_loss", "best_loss", "loss", default=None),
        "val_acc": pick(r, "val_acc", "accuracy", "acc", default=None),
        "val_macro_f1": pick(r, "val_macro_f1", "macro_f1", "f1_macro", default=None),
    })

results_df = pd.DataFrame(rows)

# If any expected metric is missing, fail with a clear message
missing_cols = [c for c in ["best_val_loss", "val_acc", "val_macro_f1"] if results_df[c].isna().all()]
if missing_cols:
    raise RuntimeError(
        f"Missing metric columns in all_results: {missing_cols}. "
        f"Available keys example: {sorted(list(all_results[0].keys()))}"
    )

results_df = results_df.sort_values(
    by=["best_val_loss", "val_macro_f1", "val_acc"],
    ascending=[True, False, False]
).reset_index(drop=True)

print(results_df.head())

# ---- Select best model ----
BEST_MODEL_NAME = results_df.iloc[0]["Model"]
BEST_MODEL_ROW = results_df.iloc[0].to_dict()

print("BEST_MODEL_NAME:", BEST_MODEL_NAME)
print(json.dumps(BEST_MODEL_ROW, indent=2))

best_res = next(r for r in all_results if pick(r, "model_name", "Model") == BEST_MODEL_NAME)

#%% (cell 62)
# ---- Build results dataframe from all_results ----
results_df = pd.DataFrame([
    {
        "Model": r["model_name"],
        "best_val_loss": r["best_val_loss"],
        "val_acc": r["val_acc"],
        "val_macro_f1": r["val_macro_f1"],
    }
    for r in all_results
]).sort_values(
    by=["best_val_loss", "val_macro_f1", "val_acc"],
    ascending=[True, False, False]
).reset_index(drop=True)

print(results_df.head())

# ---- Select best model ----
BEST_MODEL_NAME = results_df.iloc[0]["Model"]
BEST_MODEL_ROW = results_df.iloc[0].to_dict()

print("BEST_MODEL_NAME:", BEST_MODEL_NAME)
print(json.dumps(BEST_MODEL_ROW, indent=2))

best_res = next(r for r in all_results if r["model_name"] == BEST_MODEL_NAME)

#%% [markdown] (cell 63)
# ## 15. Best Model Results (only best model plots, polished)

#%% [markdown] (cell 64)
# ## 19. Automatic Run Report (artefact paths + key metrics)

#%% [markdown] (cell 65)
# ## Neural Models & Ablation Experiments
# 
# Defines and trains the selected neural variants (ablations) using the shared training utilities, class weights, and consistent preprocessing/vocabulary.

#%% [markdown] (cell 66)
# Trains selected neural ablations to understand which components contribute most to performance.

#%% (cell 67)
import torch
from experiments.neural_variants import BiLSTMOnlyClassifier
from training.loss_functions import get_loss_function
from training.trainer import Trainer
from utils.device_manager import get_device

device = get_device()

model_bilstm = BiLSTMOnlyClassifier(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    embedding_matrix=embedding_matrix,
    lstm_hidden_dim=128,
    lstm_layers=1,
    num_classes=6,
    dropout=0.3
).to(device)

optimizer = torch.optim.Adam(model_bilstm.parameters(), lr=1e-3)
loss_fn = get_loss_function()

trainer = Trainer(model_bilstm, optimizer, loss_fn, device)

for epoch in range(5):
    train_loss = trainer.train_epoch(train_loader)
    val_metrics = trainer.evaluate(val_loader)
    print(f"[BiLSTM] epoch={epoch+1} loss={train_loss:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}")

test_metrics_bilstm = trainer.evaluate(test_loader)
print("BiLSTM Test:", test_metrics_bilstm)

#%% [markdown] (cell 68)
# ## Evaluation, Plots & Error Analysis
# 
# Computes predictions/probabilities, generates confusion matrices and learning curves, and produces error analyses and (where applicable) attention visualisations.

#%% [markdown] (cell 69)
# Evaluates the trained models, generates plots (confusion matrix, learning curves, ROC), and performs error/attention analysis.

#%% (cell 70)
import numpy as np
from evaluation.confusion_matrix import confusion_and_report
from evaluation.classwise_analysis import classwise_metrics
from evaluation.error_analysis import build_error_table

# Example: from TF-IDF baseline
y_true = np.array(y_test)
y_pred = np.array(preds_lr)

cm, report = confusion_and_report(y_true, y_pred, label_names=label_names)
print(report)
print(cm)

rows = classwise_metrics(y_true, y_pred, label_names=label_names)
print(rows[:2])  # preview

err_df = build_error_table(
    texts=test_texts,
    y_true=y_true,
    y_pred=y_pred,
    label_names=label_names,
    probs=probs_lr
)
err_df.to_csv("error_analysis_logreg.csv", index=False)
print("✅ Saved error_analysis_logreg.csv with misclassified examples.")

#%% (cell 71)
print("vocab_size:", vocab_size)
print("embedding_dim:", embedding_dim)
print("embedding_matrix shape:", tuple(embedding_matrix.shape))
print("train batches:", len(train_loader))
print("val batches:", len(val_loader))
print("test batches:", len(test_loader))

#%% (cell 72)
import torch

def train_with_best_checkpoint(model, train_loader, val_loader, trainer, epochs=10, ckpt_path="best_model.pt"):
    best_f1 = -1.0
    best_epoch = -1

    for epoch in range(epochs):
        train_loss = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)

        val_f1 = val_metrics["macro_f1"]
        print(f"epoch={epoch+1} train_loss={train_loss:.4f} val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            torch.save(model.state_dict(), ckpt_path)

    print(f"✅ Best val macro-F1={best_f1:.4f} at epoch={best_epoch}. Saved to {ckpt_path}")
    return best_f1, best_epoch

#%% (cell 73)
# --- TUNING-ONLY: train with best checkpoint + early stopping (does NOT change baseline) ---

import torch

def train_with_best_checkpoint_earlystop(
    model,
    train_loader,
    val_loader,
    trainer,
    epochs=25,            # higher max epochs
    ckpt_path="best_model.pt",
    patience=4,           # stop if no improvement for this many epochs
    min_delta=1e-4,       # ignore tiny changes
    monitor_key="macro_f1"
):
    best_score = -1.0
    best_epoch = -1
    bad_epochs = 0

    for epoch in range(epochs):
        train_loss = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)

        score = float(val_metrics.get(monitor_key, 0.0))
        print(f"epoch={epoch+1} train_loss={train_loss:.4f} val_{monitor_key}={score:.4f}")

        if score > best_score + min_delta:
            best_score = score
            best_epoch = epoch + 1
            bad_epochs = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"⏹️ Early stopping: no improvement in {patience} epochs. Best epoch={best_epoch}")
                break

    print(f"✅ Best val {monitor_key}={best_score:.4f} at epoch={best_epoch}. Saved to {ckpt_path}")
    return best_score, best_epoch

#%% (cell 74)
# --- TUNING-ONLY: training with ReduceLROnPlateau + early stopping ---

import torch

def train_with_best_checkpoint_plateau(
    model,
    train_loader,
    val_loader,
    trainer,
    scheduler,
    epochs=25,
    ckpt_path="best_model.pt",
    patience=4,
    min_delta=1e-4,
    monitor_key="macro_f1"
):
    best_score = -1.0
    best_epoch = -1
    bad_epochs = 0

    for epoch in range(epochs):
        train_loss = trainer.train_epoch(train_loader)
        val_metrics = trainer.evaluate(val_loader)
        score = float(val_metrics.get(monitor_key, 0.0))

        # Step LR scheduler on validation metric
        scheduler.step(score)

        current_lr = trainer.optimizer.param_groups[0]["lr"]
        print(
            f"epoch={epoch+1} "
            f"train_loss={train_loss:.4f} "
            f"val_{monitor_key}={score:.4f} "
            f"lr={current_lr:.6f}"
        )

        if score > best_score + min_delta:
            best_score = score
            best_epoch = epoch + 1
            bad_epochs = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(
                    f"⏹️ Early stopping: no improvement in {patience} epochs. "
                    f"Best epoch={best_epoch}"
                )
                break

    print(
        f"✅ Best val {monitor_key}={best_score:.4f} "
        f"at epoch={best_epoch}. Saved to {ckpt_path}"
    )
    return best_score, best_epoch

#%% (cell 75)
# --- TUNING-ONLY: class-weighted loss for imbalance (reuses class_weights computed once) ---

import torch
import torch.nn.functional as F

# Reuse class_weights computed once from y_train (see earlier cell).
# This avoids recomputing alternative weighting schemes in multiple places.
weights = class_weights.detach().clone()

print("Class weights (reused):", weights.tolist())

def make_weighted_loss(device):
    w = weights.to(device)

    def weighted_loss(outputs, targets):
        # Trainer may pass logits or (logits, attn). Handle both safely.
        logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        return F.cross_entropy(logits, targets, weight=w)

    return weighted_loss


def tune_neural_model_weighted(
    model_name: str,
    model_cls,
    base_kwargs: dict,
    search_space: dict,
    train_loader,
    val_loader,
    test_loader,
    max_trials: int = 12,
    epochs: int = 8,
    metric_key: str = "macro_f1",
    out_dir: str = "tuning_runs_weighted"
):
    """
    Same as tune_neural_model, but uses class-weighted CrossEntropy (tuning-only).
    Keeps your baseline runs unchanged.
    """
    import os, json, random, inspect
    import numpy as np
    import torch

    from training.loss_functions import get_loss_function  # not used here, but kept for consistency
    from training.trainer import Trainer
    from utils.device_manager import get_device

    device = get_device()
    os.makedirs(out_dir, exist_ok=True)

    # local helper: keep only supported kwargs
    def _filter_kwargs_for_callable(callable_obj, kwargs: dict):
        sig = inspect.signature(callable_obj)
        allowed = set(sig.parameters.keys())
        return {k: v for k, v in kwargs.items() if k in allowed}

    def build_model_safely(model_cls, base_kwargs: dict, tuned_kwargs: dict):
        merged = dict(base_kwargs)
        merged.update(tuned_kwargs)
        filtered = _filter_kwargs_for_callable(model_cls.__init__, merged)
        return model_cls(**filtered)

    set_seed(42)

    keys = list(search_space.keys())
    values = [search_space[k] for k in keys]

    # sample configs
    sampled = []
    try:
        import itertools
        all_combos = list(itertools.product(*values))
        if len(all_combos) <= max_trials:
            sampled = all_combos
        else:
            for _ in range(max_trials):
                sampled.append(tuple(random.choice(v) for v in values))
    except Exception:
        for _ in range(max_trials):
            sampled.append(tuple(random.choice(v) for v in values))

    best = {"best_val": -1.0, "best_cfg": None, "best_ckpt": None, "best_test": None}

    for i, combo in enumerate(sampled, start=1):
        tuned_kwargs = {k: combo[j] for j, k in enumerate(keys)}

        lr = tuned_kwargs.pop("lr", 1e-3)
        weight_decay = tuned_kwargs.pop("weight_decay", 0.0)

        model = build_model_safely(model_cls, base_kwargs, tuned_kwargs).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        # weighted loss (tuning-only)
        loss_fn = make_weighted_loss(device)

        trainer = Trainer(model, optimizer, loss_fn, device)

        ckpt_path = os.path.join(out_dir, f"{model_name}_trial{i}.pt")
        history_model = train_with_history(model, train_loader, val_loader, trainer, epochs=epochs, ckpt_path=ckpt_path)

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        val_metrics = trainer.evaluate(val_loader)
        val_score = float(val_metrics.get(metric_key, 0.0))

        print(f"[{model_name}][WEIGHTED] trial {i}/{len(sampled)} val_{metric_key}={val_score:.4f} cfg={tuned_kwargs} lr={lr} wd={weight_decay}")

        if val_score > best["best_val"]:
            test_metrics = trainer.evaluate(test_loader)
            best.update({
                "best_val": val_score,
                "best_cfg": {"tuned_kwargs": tuned_kwargs, "lr": lr, "weight_decay": weight_decay},
                "best_ckpt": ckpt_path,
                "best_test": test_metrics
            })

    summary_path = os.path.join(out_dir, f"{model_name}_best.json")
    with open(summary_path, "w") as f:
        json.dump(best, f, indent=2)

    print(f"\n✅ Best {model_name} (WEIGHTED): val_{metric_key}={best['best_val']:.4f}")
    print("✅ Best config:", best["best_cfg"])
    print("✅ Test metrics:", best["best_test"])
    print("✅ Best checkpoint:", best["best_ckpt"])
    print("✅ Saved summary:", summary_path)

    return best

# --- NON-WEIGHTED TUNER (so calls to tune_neural_model work) ---
def tune_neural_model(
    model_name: str,
    model_cls,
    base_kwargs: dict,
    search_space: dict,
    train_loader,
    val_loader,
    test_loader,
    max_trials: int = 12,
    epochs: int = 8,
    metric_key: str = "macro_f1",
    out_dir: str = "tuning_runs"
):
    """Same as tune_neural_model_weighted, but uses standard CrossEntropy (no class weights)."""
    import os, json, random, inspect
    import torch
    import torch.nn.functional as F

    from training.trainer import Trainer
    from utils.device_manager import get_device

    device = get_device()
    os.makedirs(out_dir, exist_ok=True)

    # keep only supported kwargs for the model constructor
    def _filter_kwargs_for_callable(callable_obj, kwargs: dict):
        sig = inspect.signature(callable_obj)
        allowed = set(sig.parameters.keys())
        return {k: v for k, v in kwargs.items() if k in allowed}

    def build_model_safely(model_cls, base_kwargs: dict, tuned_kwargs: dict):
        merged = dict(base_kwargs)
        merged.update(tuned_kwargs)
        filtered = _filter_kwargs_for_callable(model_cls.__init__, merged)
        return model_cls(**filtered)

    set_seed(42)

    keys = list(search_space.keys())
    values = [search_space[k] for k in keys]

    # sample configs (grid if small, else random)
    sampled = []
    try:
        import itertools
        all_combos = list(itertools.product(*values))
        if len(all_combos) <= max_trials:
            sampled = all_combos
        else:
            for _ in range(max_trials):
                sampled.append(tuple(random.choice(v) for v in values))
    except Exception:
        for _ in range(max_trials):
            sampled.append(tuple(random.choice(v) for v in values))

    best = {"best_val": -1.0, "best_cfg": None, "best_ckpt": None, "best_test": None}

    for i, combo in enumerate(sampled, start=1):
        tuned_kwargs = {k: combo[j] for j, k in enumerate(keys)}

        lr = tuned_kwargs.pop("lr", 1e-3)
        weight_decay = tuned_kwargs.pop("weight_decay", 0.0)

        model = build_model_safely(model_cls, base_kwargs, tuned_kwargs).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        # standard loss
        def loss_fn(outputs, targets):
            logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            return F.cross_entropy(logits, targets)

        trainer = Trainer(model, optimizer, loss_fn, device)

        ckpt_path = os.path.join(out_dir, f"{model_name}_trial{i}.pt")
        train_with_history(model, train_loader, val_loader, trainer, epochs=epochs, ckpt_path=ckpt_path)

        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        val_metrics = trainer.evaluate(val_loader)
        val_score = float(val_metrics.get(metric_key, 0.0))

        print(f"[{model_name}] trial {i}/{len(sampled)} val_{metric_key}={val_score:.4f} cfg={tuned_kwargs} lr={lr} wd={weight_decay}")

        if val_score > best["best_val"]:
            test_metrics = trainer.evaluate(test_loader)
            best.update({
                "best_val": val_score,
                "best_cfg": {"tuned_kwargs": tuned_kwargs, "lr": lr, "weight_decay": weight_decay},
                "best_ckpt": ckpt_path,
                "best_test": test_metrics
            })

    summary_path = os.path.join(out_dir, f"{model_name}_best.json")
    with open(summary_path, "w") as f:
        json.dump(best, f, indent=2)

    print(f"\n✅ Best {model_name}: val_{metric_key}={best['best_val']:.4f}")
    print("✅ Best config:", best["best_cfg"])
    print("✅ Test metrics:", best["best_test"])
    print("✅ Best checkpoint:", best["best_ckpt"])
    print("✅ Saved summary:", summary_path)

    return best

#%% (cell 76)
def tune_tfidf_logreg(train_df, val_df):
    grid = {
        "C": [0.5, 1.0, 2.0, 4.0],
        "max_features": [20000, 50000, 100000],
        "ngram_range": [(1,1), (1,2)],
    }

    best = None
    best_loss = float("inf")

    X_train = train_df[CFG.TEXT_COL].astype(str).tolist()
    y_train = encode_labels(train_df[CFG.LABEL_COL].astype(str).tolist())

    X_val = val_df[CFG.TEXT_COL].astype(str).tolist()
    y_val = encode_labels(val_df[CFG.LABEL_COL].astype(str).tolist())

    for params in ParameterGrid(grid):
        m = make_tfidf_logreg_pipeline(**params)
        m.fit(X_train, y_train)
        val_proba = m.predict_proba(X_val)
        loss = log_loss(y_val, val_proba, labels=np.arange(CFG.NUM_CLASSES))

        if loss < best_loss:
            best_loss = loss
            best = {"params": params, "model": m, "val_loss": loss}

    return best

#%% (cell 77)

class MeanAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, h, mask):
        scores = self.proj(h).squeeze(-1)          # [B,T]
        scores = scores.masked_fill(mask == 0, -1e9)
        w = torch.softmax(scores, dim=-1)          # [B,T]
        ctx = torch.sum(h * w.unsqueeze(-1), dim=1)
        return ctx, w

class CNNText(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, num_filters=128, kernel_sizes=(3,4,5), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)  # [B,E,T]
        feats = []
        for conv in self.convs:
            f = F.relu(conv(emb))               # [B,F,T']
            f = F.max_pool1d(f, kernel_size=f.size(2)).squeeze(2)
            feats.append(f)
        out = torch.cat(feats, dim=1)
        out = self.dropout(out)
        return self.fc(out)

class BiLSTMAttn(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn = MeanAttention(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        mask = (x != 0).long()
        emb = self.embedding(x)
        h, _ = self.lstm(emb)
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)

class SimpleTransformerEncoder(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, nhead=4, ff_dim=256, num_layers=2, dropout=0.2, max_len=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, emb_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=nhead, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.attn = MeanAttention(emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, num_classes)
        self.max_len = max_len

    def forward(self, x):
        b, t = x.shape
        if t > self.max_len:
            x = x[:, :self.max_len]
            t = x.shape[1]
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        mask = (x != 0).long()
        h = self.embedding(x) + self.pos_emb(pos)
        h = self.encoder(h, src_key_padding_mask=(mask == 0))
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)

#%% (cell 78)
# --- Hyperparameter tuning RUNS (NEURAL) ---
from experiments.neural_variants import BiLSTMOnlyClassifier
from experiments.neural_variants import CNN_BiLSTM_NoAttention, BiLSTM_Attention_NoCNN

# Base kwargs used by most of your models
base_common = dict(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    embedding_matrix=embedding_matrix,
    num_classes=6
)

# Recommended search spaces (small but effective)
search_bilstm = {
    "lstm_hidden_dim": [64, 128, 256],
    "lstm_layers": [1, 2],
    "dropout": [0.2, 0.3, 0.5],
    "lr": [5e-4, 1e-3, 2e-3],
    "weight_decay": [0.0, 1e-5, 1e-4],
}

search_attn_only = {
    "dropout": [0.2, 0.3, 0.5],
    "lr": [5e-4, 1e-3, 2e-3],
    "weight_decay": [0.0, 1e-5, 1e-4],
}

search_cnn_bilstm_noattn = {
    "lstm_hidden_dim": [64, 128, 256],
    "lstm_layers": [1, 2],
    "num_filters": [64, 128, 192],
    "kernel_sizes": [(3,4,5), (2,3,4,5)],
    "dropout": [0.2, 0.3, 0.5],
    "lr": [5e-4, 1e-3, 2e-3],
    "weight_decay": [0.0, 1e-5, 1e-4],
}

search_bilstm_attn_nocnn = {
    "lstm_hidden_dim": [64, 128, 256],
    "lstm_layers": [1, 2],
    "dropout": [0.2, 0.3, 0.5],
    "lr": [5e-4, 1e-3, 2e-3],
    "weight_decay": [0.0, 1e-5, 1e-4],
}

search_cnn_only = {
    "num_filters": [64, 128, 192],
    "kernel_sizes": [(3,4,5), (2,3,4,5)],
    "dropout": [0.2, 0.3, 0.5],
    "lr": [5e-4, 1e-3, 2e-3],
    "weight_decay": [0.0, 1e-5, 1e-4],
}

# --- Tune each model (macro_f1 objective) ---
best_bilstm = tune_neural_model(
    model_name="bilstm_only",
    model_cls=BiLSTMOnlyClassifier,
    base_kwargs=base_common,
    search_space=search_bilstm,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    max_trials=12,
    epochs=25
)

best_attn = tune_neural_model(
    model_name="attn_only",
    model_cls=AttentionOnlyClassifier,
    base_kwargs=base_common,
    search_space=search_attn_only,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    max_trials=8,
    epochs=25
)

best_cnn = tune_neural_model(
    model_name="cnn_only",
    model_cls=CNNOnlyClassifier,
    base_kwargs=base_common,
    search_space=search_cnn_only,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    max_trials=10,
    epochs=25
)

best_hybrid_cnn_bilstm_noattn = tune_neural_model(
    model_name="cnn_bilstm_noattn",
    model_cls=CNN_BiLSTM_NoAttention,
    base_kwargs=base_common,
    search_space=search_cnn_bilstm_noattn,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    max_trials=12,
    epochs=25
)

best_hybrid_bilstm_attn_nocnn = tune_neural_model(
    model_name="bilstm_attn_nocnn",
    model_cls=BiLSTM_Attention_NoCNN,
    base_kwargs=base_common,
    search_space=search_bilstm_attn_nocnn,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    max_trials=12,
    epochs=25
)

#%% (cell 79)

class MeanAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, h, mask):
        scores = self.proj(h).squeeze(-1)          # [B,T]
        scores = scores.masked_fill(mask == 0, -1e9)
        w = torch.softmax(scores, dim=-1)          # [B,T]
        ctx = torch.sum(h * w.unsqueeze(-1), dim=1)
        return ctx, w

class CNNText(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, num_filters=128, kernel_sizes=(3,4,5), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)  # [B,E,T]
        feats = []
        for conv in self.convs:
            f = F.relu(conv(emb))               # [B,F,T']
            f = F.max_pool1d(f, kernel_size=f.size(2)).squeeze(2)
            feats.append(f)
        out = torch.cat(feats, dim=1)
        out = self.dropout(out)
        return self.fc(out)

class BiLSTMAttn(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn = MeanAttention(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        mask = (x != 0).long()
        emb = self.embedding(x)
        h, _ = self.lstm(emb)
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)

class SimpleTransformerEncoder(nn.Module):
    def __init__(self, vocab_size, num_classes, emb_dim=128, nhead=4, ff_dim=256, num_layers=2, dropout=0.2, max_len=256):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, emb_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=nhead, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.attn = MeanAttention(emb_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, num_classes)
        self.max_len = max_len

    def forward(self, x):
        b, t = x.shape
        if t > self.max_len:
            x = x[:, :self.max_len]
            t = x.shape[1]
        pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, t)
        mask = (x != 0).long()
        h = self.embedding(x) + self.pos_emb(pos)
        h = self.encoder(h, src_key_padding_mask=(mask == 0))
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)

#%% (cell 80)
# --- Train/Eval: CNN + Attention pooling (No BiLSTM) ---

import torch
from training.loss_functions import get_loss_function
from training.trainer import Trainer
from utils.device_manager import get_device

device = get_device()

model_cnn_attn = CNNAttentionOnlyClassifier(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    embedding_matrix=embedding_matrix,
    num_filters=128,
    kernel_sizes=(3,4,5),
    num_classes=6,
    dropout=0.3
).to(device)

optimizer = torch.optim.Adam(model_cnn_attn.parameters(), lr=1e-3)
loss_fn = get_loss_function()
trainer = Trainer(model_cnn_attn, optimizer, loss_fn, device)

train_with_best_checkpoint_earlystop(
    model_cnn_attn, train_loader, val_loader, trainer,
    epochs=25, ckpt_path="cnn_attn_best.pt",
    patience=4, monitor_key="macro_f1"
)

model_cnn_attn.load_state_dict(torch.load("cnn_attn_best.pt", map_location=device))
test_metrics_cnn_attn = trainer.evaluate(test_loader)
print("CNN+Attention (No BiLSTM) Test:", test_metrics_cnn_attn)

#%% (cell 81)
# --- Hyperparameter tuning: CNN + Attention (No BiLSTM) ---

search_cnn_attn = {
    "num_filters": [64, 128, 192],
    "kernel_sizes": [(3,4,5), (2,3,4,5)],
    "dropout": [0.2, 0.3, 0.5],
    "lr": [5e-4, 1e-3, 2e-3],
    "weight_decay": [0.0, 1e-5, 1e-4],
}

best_cnn_attn = tune_neural_model_weighted(
    model_name="cnn_attn_nobilstm",
    model_cls=CNNAttentionOnlyClassifier,
    base_kwargs=base_common,                # uses vocab_size, embedding_dim, embedding_matrix, num_classes
    search_space=search_cnn_attn,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    max_trials=12,
    epochs=25
)

#%% (cell 82)
# --- Weighted-loss tuning: CNN + Attention (No BiLSTM) ---

best_weighted_cnn_attn = tune_neural_model_weighted(
    model_name="cnn_attn_nobilstm",
    model_cls=CNNAttentionOnlyClassifier,
    base_kwargs=base_common,
    search_space=search_cnn_attn,
    train_loader=train_loader,
    val_loader=val_loader,
    test_loader=test_loader,
    max_trials=12,
    epochs=25
)

#%% (cell 83)
import torch
from experiments.neural_variants import BiLSTMOnlyClassifier
from training.loss_functions import get_loss_function
from training.trainer import Trainer
from training.scheduler import get_scheduler
from training.early_stopping import EarlyStopping
from utils.device_manager import get_device

device = get_device()

model_bilstm = BiLSTMOnlyClassifier(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    embedding_matrix=embedding_matrix,
    lstm_hidden_dim=128,
    lstm_layers=1,
    num_classes=6,
    dropout=0.3
).to(device)

# Optional speed-up (PyTorch 2.x). Safe to skip when Triton isn't available (common on Windows).
try:
    import triton  # noqa: F401
    model_bilstm = torch.compile(model_bilstm)
except Exception as e:
    print("torch.compile skipped (safe):", type(e).__name__)

# Optimizer: AdamW often generalizes better than Adam; fused=True if available
try:
    optimizer = torch.optim.AdamW(model_bilstm.parameters(), lr=1e-3, fused=True)
except TypeError:
    optimizer = torch.optim.AdamW(model_bilstm.parameters(), lr=1e-3)

class_weights = class_weights.to(device)
loss_fn = get_loss_function(class_weights)
trainer = Trainer(model_bilstm, optimizer, loss_fn, device)
scheduler = get_scheduler(optimizer)
early_stopper = EarlyStopping(patience=5, min_delta=0.001)

best_f1 = -1.0
best_state = None

max_epochs = 25  # higher for better accuracy, early stopping prevents overfitting
for epoch in range(max_epochs):
    train_loss = trainer.train_epoch(train_loader)
    val_metrics = trainer.evaluate(val_loader)

    val_f1 = float(val_metrics["macro_f1"])
    scheduler.step(val_f1)
    early_stopper.step(val_f1)

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_state = {k: v.detach().cpu().clone() for k, v in model_bilstm.state_dict().items()}

    print(f"[BiLSTM] epoch={epoch+1} loss={train_loss:.4f} val_macro_f1={val_f1:.4f}")

    if early_stopper.should_stop:
        print("Early stopping triggered.")
        break

# Restore best checkpoint before testing
if best_state is not None:
    model_bilstm.load_state_dict({k: v.to(device) for k, v in best_state.items()})

test_metrics_bilstm = trainer.evaluate(test_loader)
print("BiLSTM Test:", test_metrics_bilstm)

#%% (cell 84)
def ensemble_predict_proba(trained_models, loaders_or_df):
    """
    trained_models: dict name -> {"entry": entry, "model": trained_model_object}
    loaders_or_df: dict name -> loader_or_df for that model kind
    Returns averaged probabilities over all models.
    """
    y_true_ref = None
    probs_list = []

    for name, pack in trained_models.items():
        entry = pack["entry"]
        model = pack["model"]
        data = loaders_or_df[name]  # test_loader for torch, test_df for sklearn

        y_true, y_proba = model_predict_proba(entry, model, data, device=DEVICE)
        if y_true_ref is None:
            y_true_ref = y_true
        else:
            # sanity: ensure same order/length
            assert len(y_true_ref) == len(y_true)

        probs_list.append(y_proba)

    avg_proba = np.mean(probs_list, axis=0)
    return y_true_ref, avg_proba

#%% [markdown] (cell 85)
# ## 8. Training Utilities (25 epochs, best checkpoint by min val loss, full histories)

#%% (cell 86)
def model_predict_proba(entry, model, loader_or_df, device=DEVICE):
    """
    Returns:
      y_true (np array int)
      y_proba (np array float, shape [N, C])
    """
    kind = entry["kind"]

    if kind == "torch":
        model.eval()
        all_probs, all_y = [], []
        with torch.no_grad():
            for xb, yb in loader_or_df:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                probs = torch.softmax(logits, dim=-1)
                all_probs.append(probs.detach().cpu().numpy())
                all_y.append(yb.detach().cpu().numpy())
        y_true = np.concatenate(all_y, axis=0)
        y_proba = np.concatenate(all_probs, axis=0)
        return y_true, y_proba

    elif kind == "sklearn":
        # loader_or_df must be a dataframe
        df = loader_or_df
        X = df[CFG.TEXT_COL].astype(str).tolist()
        y_true = encode_labels(df[CFG.LABEL_COL].astype(str).tolist())
        y_proba = model.predict_proba(X)
        return y_true, y_proba

    else:
        raise ValueError(f"Unknown model kind: {kind}")

#%% (cell 87)
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import log_loss

def tuning_grid(cfg: Config):
    grid = []
    for lr in cfg.LR_GRID:
        for wd in cfg.WD_GRID:
            for dr in cfg.DROPOUT_GRID:
                for bs in cfg.BATCH_GRID:
                    grid.append({"lr": lr, "weight_decay": wd, "dropout": dr, "batch_size": bs})
    return grid

GRID = tuning_grid(CFG)
print("Trials per TORCH architecture:", len(GRID))

def score_for_selection(res):
    # lower val loss is better; higher f1/acc is better (hence minus)
    return (res["best_val_loss"], -res["val_macro_f1"], -res["val_acc"])


# ---- sklearn tuning grid for TF-IDF LogReg ----
SK_GRID = list(ParameterGrid({
    "C": [0.5, 1.0, 2.0, 4.0],
    "max_features": [20000, 50000, 100000],
    "ngram_range": [(1, 1), (1, 2)],
}))
print("Trials for TF-IDF LogReg:", len(SK_GRID))

all_results = []
deep_results = []

for model_key, spec in MODEL_REGISTRY.items():
    print(f"\n=== Tuning {model_key} ===")
    best_res = None

    # ==========================================================
    # CASE A: TORCH MODELS (your existing training loop)
    # ==========================================================
    if spec.get("kind", "torch") == "torch":
        for t, hp in enumerate(GRID, start=1):
            name = f"{model_key}_lr{hp['lr']}_wd{hp['weight_decay']}_dr{hp['dropout']}_bs{hp['batch_size']}"
            res = fit_model_25epochs(
                model_name=name,
                model=spec["constructor"](),
                batch_size=hp["batch_size"],
                lr=hp["lr"],
                weight_decay=hp["weight_decay"],
                dropout=hp["dropout"],
            )
            deep_results.append(res)
            if best_res is None or score_for_selection(res) < score_for_selection(best_res):
                best_res = res
            print(f"[{t:02d}/{len(GRID)}] {name} | best_epoch={res['best_epoch']} "
                  f"val_loss={res['best_val_loss']:.4f} val_f1={res['val_macro_f1']:.4f} val_acc={res['val_acc']:.4f}")

        all_results.append(best_res)
        print(f"--> Best for {model_key}: {best_res['model_name']} | "
              f"val_loss={best_res['best_val_loss']:.4f}, val_f1={best_res['val_macro_f1']:.4f}, val_acc={best_res['val_acc']:.4f}")


    # ==========================================================
    # CASE B: SKLEARN MODEL (TF-IDF LogReg)
    # ==========================================================
    elif spec["kind"] == "sklearn":
        # Prepare raw texts + labels for sklearn
        X_train = train_df[CFG.TEXT_COL].astype(str).tolist()
        y_train = encode_labels(train_df[CFG.LABEL_COL].astype(str).tolist())

        X_val = val_df[CFG.TEXT_COL].astype(str).tolist()
        y_val = encode_labels(val_df[CFG.LABEL_COL].astype(str).tolist())

        # For consistency with other models, we compute:
        # - "best_val_loss" as log_loss on val
        # - "val_acc" and "val_macro_f1" by using your existing metric helpers if present
        #   otherwise we compute accuracy and macro-f1 directly.
        from sklearn.metrics import accuracy_score, f1_score

        for t, hp in enumerate(SK_GRID, start=1):
            name = f"{model_key}_C{hp['C']}_mf{hp['max_features']}_ng{hp['ngram_range'][0]}-{hp['ngram_range'][1]}"

            model = make_tfidf_logreg_pipeline(C=hp["C"], max_features=hp["max_features"], ngram_range=hp["ngram_range"])
            model.fit(X_train, y_train)

            val_proba = model.predict_proba(X_val)
            val_pred = val_proba.argmax(axis=1)

            vloss = log_loss(y_val, val_proba, labels=np.arange(CFG.NUM_CLASSES))
            vacc = accuracy_score(y_val, val_pred)
            vf1 = f1_score(y_val, val_pred, average="macro")

            # Create a result dict shaped like your torch ones so downstream code stays uniform
            res = {
                "model_name": name,
                "best_epoch": 0,                 # not applicable
                "best_val_loss": float(vloss),
                "val_acc": float(vacc),
                "val_macro_f1": float(vf1),
                "lr": None,
                "weight_decay": None,
                "dropout": None,
                "batch_size": None,
                "sk_params": hp,
                "sk_model": model,               # keep the trained model for later evaluation/plots
            }

            deep_results.append(res)
            if best_res is None or score_for_selection(res) < score_for_selection(best_res):
                best_res = res

            print(f"[{t:02d}/{len(SK_GRID)}] {name} | val_loss={vloss:.4f} val_f1={vf1:.4f} val_acc={vacc:.4f}")

        all_results.append(best_res)
        print(f"--> Best for {model_key}: {best_res['model_name']} | "
              f"val_loss={best_res['best_val_loss']:.4f}, val_f1={best_res['val_macro_f1']:.4f}, val_acc={best_res['val_acc']:.4f}")


    else:
        raise ValueError(f"Unknown model kind for {model_key}: {spec.get('kind')}")

# ---- Save tuning results ----
pd.DataFrame([{
    "model_name": r["model_name"],
    "best_epoch": r["best_epoch"],
    "best_val_loss": r["best_val_loss"],
    "val_acc": r["val_acc"],
    "val_macro_f1": r["val_macro_f1"],
    "lr": r.get("lr"), "weight_decay": r.get("weight_decay"), "dropout": r.get("dropout"), "batch_size": r.get("batch_size"),
    "sk_params": r.get("sk_params", None),
} for r in deep_results]).to_csv(RUN_DIR / "tuning_results_deep.csv", index=False)

print("Saved:", RUN_DIR / "tuning_results_deep.csv")

#%% [markdown] (cell 88)
# # Dissertation Notebook (Rebuilt & Execution‑Proof)
# 
# This notebook is **self‑contained** (no custom module imports) and is designed to run **top‑to‑bottom** in one click.
# 
# It implements the full experimental pipeline required for the dissertation:
# 
# - Deterministic model registry (`MODEL_REGISTRY`) → no silent skipping  
# - Reproducible runs (seeds + version logging)  
# - 25‑epoch training **for every deep model** with full 25‑point histories  
# - Best‑checkpoint selection by **minimum validation loss** (while still training 25 epochs)  
# - Normalised confusion matrices (`normalize="true"`) for **every model** + a final best‑model confusion matrix  
# - 25‑epoch loss & accuracy curves (x‑axis explicitly **1..25**) for every model + dedicated best‑model plots  
# - Multi‑class ROC–AUC (OvR) per model + per‑class AUC + macro/micro averages, plus best‑model ROC plot  
# - Systematic hyperparameter tuning loop (controlled grid) and a robust “best model” criterion  
# - High‑resolution, dissertation‑ready figure saving  
# - Final “Run Report” with saved artefact paths and metrics
# 
# > **Important**: set `DATA_PATH` in the configuration cell below to your dataset CSV file.

#%% (cell 89)

import os, sys, json, time, random, platform
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import matplotlib.pyplot as plt

def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_versions():
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "sklearn": __import__("sklearn").__version__,
        "matplotlib": __import__("matplotlib").__version__,
    }

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

#%% [markdown] (cell 90)
# ## 9. Plotting Helpers (25‑epoch axes, normalised confusion matrices, ROC–AUC)

#%% [markdown] (cell 91)
# ## 7. Models (CNN, BiLSTM+Attention, Transformer Encoder)

#%% [markdown] (cell 92)
# ## 18. Comparison Statement + Dissertation Interpretation

#%% [markdown] (cell 93)
# ## 16. Best Model Sanity Checks (6-class prediction coverage + per-class metrics)

#%% (cell 94)

pred_classes = np.unique(best_res["y_test_pred"]).tolist()
missing_pred = [i for i in range(CFG.NUM_CLASSES) if i not in pred_classes]
print("Predicted classes present:", [id_to_label[i] for i in pred_classes])
if missing_pred:
    print("WARNING: Best model never predicted:", [id_to_label[i] for i in missing_pred])
else:
    print("OK: Best model predicts all 6 classes at least once.")

print("\nClassification report (BEST model, test set):\n")
print(classification_report(best_res["y_test_true"], best_res["y_test_pred"], target_names=LABEL_NAMES, digits=4))

#%% (cell 95)

tfidf = TfidfVectorizer(
    ngram_range=(1,2),
    max_features=60000,
    sublinear_tf=True,
    min_df=2
)

X_train = tfidf.fit_transform(train_df[CFG.TEXT_COL])
X_val   = tfidf.transform(val_df[CFG.TEXT_COL])
X_test  = tfidf.transform(test_df[CFG.TEXT_COL])

y_train = encode_labels(train_df[CFG.LABEL_COL])
y_val   = encode_labels(val_df[CFG.LABEL_COL])
y_test  = encode_labels(test_df[CFG.LABEL_COL])

clf = LogisticRegression(max_iter=4000, class_weight="balanced")
clf.fit(X_train, y_train)

test_pred = clf.predict(X_test)
print("TF-IDF+LogReg test_acc:", accuracy_score(y_test, test_pred),
      "test_macro_f1:", f1_score(y_test, test_pred, average="macro"))

plot_normalised_confusion_matrix(
    y_test, test_pred,
    title="TF-IDF + Logistic Regression — Normalised Confusion Matrix (Test)",
    filename="cm_tfidf_logreg_normalised.png"
)

#%% [markdown] (cell 96)
# ## 13. Per‑Model Outputs (25‑epoch loss/acc, normalised CM, ROC–AUC + per-class table)

#%% (cell 97)

rows = []
for res in all_results:
    name = res["model_name"]
    hist = res["history"]

    plot_loss_curves(hist, f"{name} — Loss Curves (25 epochs)", f"loss_{name}.png")
    plot_accuracy_curves(hist, f"{name} — Accuracy Curves (25 epochs)", f"acc_{name}.png")

    plot_normalised_confusion_matrix(
        res["y_test_true"], res["y_test_pred"],
        f"{name} — Normalised Confusion Matrix (Test)",
        f"cm_{name}_normalised.png"
    )

    per_auc, macro_auc, micro_auc = plot_roc_curves(
        res["y_test_true"], res["y_test_probs"],
        f"{name} — Multi‑Class ROC (OvR)",
        f"roc_{name}.png"
    )

    row = {
        "Model": name,
        "BestEpoch": res["best_epoch"],
        "ValLoss(best)": res["best_val_loss"],
        "ValAcc": res["val_acc"],
        "ValMacroF1": res["val_macro_f1"],
        "ROC_AUC_macro": macro_auc,
        "ROC_AUC_micro": micro_auc,
    }
    for cls, v in per_auc.items():
        row[f"AUC_{cls}"] = v
    rows.append(row)

results_df = pd.DataFrame(rows).sort_values(by=["ValLoss(best)", "ValMacroF1", "ValAcc"], ascending=[True, False, False])
results_df.to_csv(RUN_DIR / "model_comparison_final.csv", index=False)
print("Saved:", RUN_DIR / "model_comparison_final.csv")
results_df

#%% (cell 98)

plot_loss_curves(best_res["history"],
    title=f"BEST MODEL — {BEST_MODEL_NAME}\nTraining vs Validation Loss (25 epochs)",
    filename="BEST_loss_curve.png"
)

plot_accuracy_curves(best_res["history"],
    title=f"BEST MODEL — {BEST_MODEL_NAME}\nTraining vs Validation Accuracy (25 epochs)",
    filename="BEST_accuracy_curve.png"
)

plot_normalised_confusion_matrix(
    best_res["y_test_true"], best_res["y_test_pred"],
    title=f"BEST MODEL — {BEST_MODEL_NAME}\nNormalised Confusion Matrix (Test)",
    filename="BEST_confusion_matrix_normalised.png"
)

best_auc_per_class, best_auc_macro, best_auc_micro = plot_roc_curves(
    best_res["y_test_true"], best_res["y_test_probs"],
    title=f"BEST MODEL — {BEST_MODEL_NAME}\nMulti‑Class ROC (OvR)",
    filename="BEST_roc_auc.png"
)

pd.DataFrame({
    "class": list(best_auc_per_class.keys()),
    "AUC": list(best_auc_per_class.values())
}).sort_values("AUC", ascending=False)

#%% (cell 99)

def compare_metric(name, new, old):
    if old is None:
        return f"- {name}: new={new:.4f} (no previous value provided)"
    delta = new - old
    direction = "improves" if delta > 0 else ("matches" if abs(delta) < 1e-9 else "degrades")
    return f"- {name}: previous={old:.4f}, new={new:.4f} → {direction} by {delta:+.4f}"

print("Comparison vs previous work:\n")
print(compare_metric("Accuracy", NEW["test_acc"], PREVIOUS_BEST.get("test_acc") or None))
print(compare_metric("Macro‑F1", NEW["test_macro_f1"], PREVIOUS_BEST.get("test_macro_f1") or None))
print(compare_metric("Macro ROC–AUC", NEW["roc_auc_macro"], PREVIOUS_BEST.get("roc_auc_macro") or None))

print("\nInterpretation (edit for dissertation):")
print(
    "The selected best model is chosen using a robust multi-class criterion prioritising minimum validation loss "
    "and high macro-F1, rather than accuracy alone. Generalisation is improved through class-weighted loss, "
    "label smoothing, AdamW with weight decay, cosine learning-rate scheduling, and best-checkpoint selection. "
    "The normalised confusion matrix allows direct class-wise comparison across all six emotions."
)

#%% (cell 100)

PREVIOUS_BEST = {
    "model_name": "YOUR_PREVIOUS_BEST_MODEL_NAME",
    "test_acc": 0.00,
    "test_macro_f1": 0.00,
    "roc_auc_macro": 0.00,
}

NEW = {
    "model_name": BEST_MODEL_NAME,
    "test_acc": float(BEST_MODEL_ROW.get("ValAcc", 0.0)),        # use test metrics if you add them; val shown here
    "test_macro_f1": float(BEST_MODEL_ROW.get("ValMacroF1", 0.0)),
    "roc_auc_macro": float(BEST_MODEL_ROW.get("ROC_AUC_macro", 0.0)),
}

print("Previous best:", PREVIOUS_BEST)
print("New best:", NEW)

#%% (cell 101)

run_report = {
    "run_dir": str(RUN_DIR),
    "figures_dir": str(FIG_DIR),
    "checkpoints_dir": str(CKPT_DIR),
    "best_model_name": BEST_MODEL_NAME,
    "best_epoch": int(BEST_MODEL_ROW["BestEpoch"]),
    "best_val_loss": float(BEST_MODEL_ROW["ValLoss(best)"]),
    "best_val_acc": float(BEST_MODEL_ROW["ValAcc"]),
    "best_val_macro_f1": float(BEST_MODEL_ROW["ValMacroF1"]),
    "best_macro_auc": float(BEST_MODEL_ROW["ROC_AUC_macro"]),
    "best_micro_auc": float(BEST_MODEL_ROW["ROC_AUC_micro"]),
    "saved_figures": sorted([p.name for p in FIG_DIR.glob("*.png")]),
    "tables": {
        "class_distribution": str(RUN_DIR / "class_distribution.csv"),
        "tuning_results_deep": str(RUN_DIR / "tuning_results_deep.csv"),
        "model_comparison_final": str(RUN_DIR / "model_comparison_final.csv"),
    }
}
(Path(RUN_DIR) / "run_report.json").write_text(json.dumps(run_report, indent=2))
print(json.dumps(run_report, indent=2))
print("Saved run report:", RUN_DIR / "run_report.json")

#%% (cell 102)
import torch
from training.loss_functions import get_loss_function
from training.trainer import Trainer
from utils.device_manager import get_device

device = get_device()

model_attn_only = AttentionOnlyClassifier(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    embedding_matrix=embedding_matrix,
    num_classes=6,
    dropout=0.3
).to(device)

optimizer = torch.optim.Adam(model_attn_only.parameters(), lr=1e-3)
loss_fn = get_loss_function()
trainer = Trainer(model_attn_only, optimizer, loss_fn, device)

history_model_attn_only = train_with_history(model_attn_only, train_loader, val_loader, trainer,
    epochs=10, ckpt_path="attn_only_best.pt"
)

model_attn_only.load_state_dict(torch.load("attn_only_best.pt", map_location=device))
test_metrics_attn_only = trainer.evaluate(test_loader)
print("Attention-only Test:", test_metrics_attn_only)

#%% (cell 103)
import torch
from training.loss_functions import get_loss_function
from training.trainer import Trainer
from utils.device_manager import get_device

device = get_device()

model_cnn_only = CNNOnlyClassifier(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    embedding_matrix=embedding_matrix,
    num_filters=128,
    kernel_sizes=(3,4,5),
    num_classes=6,
    dropout=0.3
).to(device)

optimizer = torch.optim.Adam(model_cnn_only.parameters(), lr=1e-3)
loss_fn = get_loss_function()
trainer = Trainer(model_cnn_only, optimizer, loss_fn, device)

history_model_cnn_only = train_with_history(model_cnn_only, train_loader, val_loader, trainer,
    epochs=10, ckpt_path="cnn_only_best.pt"
)

model_cnn_only.load_state_dict(torch.load("cnn_only_best.pt", map_location=device))
test_metrics_cnn_only = trainer.evaluate(test_loader)
print("CNN-only Test:", test_metrics_cnn_only)

#%% (cell 104)
import torch
from models.emotion_classifier import EmotionClassifier

full_model = EmotionClassifier(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    embedding_matrix=embedding_matrix,
    num_filters=128,
    kernel_sizes=[3,4,5],
    lstm_hidden_dim=128,
    lstm_layers=1,
    num_classes=6,
    dropout=0.3
).to(device)

optimizer = torch.optim.Adam(full_model.parameters(), lr=1e-3)
trainer = Trainer(full_model, optimizer, loss_fn, device)

history_full_model = train_with_history(full_model, train_loader, val_loader, trainer, epochs=10, ckpt_path="full_best.pt")

full_model.load_state_dict(torch.load("full_best.pt", map_location=device))
test_metrics_full = trainer.evaluate(test_loader)
print("Full Model Test:", test_metrics_full)

#%% (cell 105)
print("Full Model Test:", test_metrics_full)

#%% (cell 106)
results = []

# 1) TF-IDF + LogReg (already done)
results.append({
    "Model": "TF-IDF + Logistic Regression",
    "Accuracy": metrics_lr["accuracy"],
    "Macro-F1": metrics_lr["macro_f1"],
    "Weighted-F1": metrics_lr["weighted_f1"]
})

# 2) BiLSTM-only
results.append({
    "Model": "BiLSTM-only",
    "Accuracy": test_metrics_bilstm["accuracy"],
    "Macro-F1": test_metrics_bilstm["macro_f1"],
    "Weighted-F1": test_metrics_bilstm["weighted_f1"]
})

# 3) Attention-only
results.append({
    "Model": "Attention-only",
    "Accuracy": test_metrics_attn_only["accuracy"],
    "Macro-F1": test_metrics_attn_only["macro_f1"],
    "Weighted-F1": test_metrics_attn_only["weighted_f1"]
})

# 4) CNN-only
results.append({
    "Model": "CNN-only",
    "Accuracy": test_metrics_cnn_only["accuracy"],
    "Macro-F1": test_metrics_cnn_only["macro_f1"],
    "Weighted-F1": test_metrics_cnn_only["weighted_f1"]
})


# 5) CNN+BiLSTM (no attention)
results.append({
    "Model": "CNN+BiLSTM (No Attention)",
    "Accuracy": test_metrics_no_attn["accuracy"],
    "Macro-F1": test_metrics_no_attn["macro_f1"],
    "Weighted-F1": test_metrics_no_attn["weighted_f1"]
})

# 6) BiLSTM+Attention (no CNN)
results.append({
    "Model": "BiLSTM+Attention (No CNN)",
    "Accuracy": test_metrics_no_cnn["accuracy"],
    "Macro-F1": test_metrics_no_cnn["macro_f1"],
    "Weighted-F1": test_metrics_no_cnn["weighted_f1"]
})

# 7) Full model
results.append({
    "Model": "Full Model (CNN+BiLSTM+Attention)",
    "Accuracy": test_metrics_full["accuracy"],
    "Macro-F1": test_metrics_full["macro_f1"],
    "Weighted-F1": test_metrics_full["weighted_f1"]
})

#%% (cell 107)
# --- Convert results -> DataFrame and sort (best first) ---
import pandas as pd

results_df = pd.DataFrame(results)

# Choose what "best" means:
# Recommended: Macro-F1 (balanced across classes)
results_df = results_df.sort_values("Macro-F1", ascending=False).reset_index(drop=True)

display(results_df)

#%% (cell 108)
# --- Print best model ---
best_row = results_df.iloc[0]
print("🏆 Best model is:", best_row["Model"])
print("Accuracy:", best_row["Accuracy"])
print("Macro-F1:", best_row["Macro-F1"])
print("Weighted-F1:", best_row["Weighted-F1"])

#%% (cell 109)
# --- Select and store best model ---
best_row = results_df.iloc[0]
best_model_name = best_row["Model"]

print("🏆 Best model is:", best_model_name)

#%% (cell 110)
import torch
import numpy as np

def predict_neural_model(model, dataloader, device):
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            logits, _ = model(inputs)
            all_logits.append(logits.cpu())
            all_labels.append(labels)

    all_logits = torch.cat(all_logits, dim=0).numpy()   # (N, C)
    all_labels = torch.cat(all_labels, dim=0).numpy()   # (N,)
    y_pred = np.argmax(all_logits, axis=1)

    # convert logits -> probabilities
    probs = np.exp(all_logits) / np.sum(np.exp(all_logits), axis=1, keepdims=True)

    return all_labels, y_pred, probs

#%% (cell 111)
# --- CNN+Attention: confusion matrix + error analysis CSV (using cnn_attn_best.pt) ---

model_cnn_attn.load_state_dict(torch.load("cnn_attn_best.pt", map_location=device))

y_true_ca, y_pred_ca, probs_ca = predict_neural_model(model_cnn_attn, test_loader, device)

from evaluation.confusion_matrix import confusion_and_report
from evaluation.error_analysis import build_error_table

cm_ca, report_ca = confusion_and_report(y_true_ca, y_pred_ca, label_names=label_names)
print("=== CNN+Attention (No BiLSTM) Classification Report ===")
print(report_ca)
print("=== CNN+Attention (No BiLSTM) Confusion Matrix ===")
print(cm_ca)

err_df_ca = build_error_table(
    texts=test_texts,
    y_true=y_true_ca,
    y_pred=y_pred_ca,
    label_names=label_names,
    probs=probs_ca
)

err_df_ca.to_csv("error_analysis_cnn_attn.csv", index=False)
print("✅ Saved: error_analysis_cnn_attn.csv")

#%% (cell 112)
# Example: you already did
# full_model.load_state_dict(torch.load("full_best.pt", map_location=device))

y_true, y_pred, probs = predict_neural_model(full_model, test_loader, device)

from evaluation.confusion_matrix import confusion_and_report
from evaluation.classwise_analysis import classwise_metrics
from evaluation.error_analysis import build_error_table

cm, report = confusion_and_report(y_true, y_pred, label_names=label_names)
print(report)
print(cm)

rows = classwise_metrics(y_true, y_pred, label_names=label_names)
print(rows[:2])  # preview

# Error analysis table (misclassified examples)
err_df = build_error_table(
    texts=test_texts,
    y_true=y_true,
    y_pred=y_pred,
    label_names=label_names,
    probs=probs
)

err_df.to_csv("error_analysis_best_model.csv", index=False)
print("✅ Saved: error_analysis_best_model.csv")

#%% (cell 113)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

def plot_multiclass_roc_auc(y_true, probs, class_names, title="ROC Curves (OvR)"):
    n_classes = probs.shape[1]
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig = plt.figure()
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()

# Example:
plot_multiclass_roc_auc(y_true, probs, label_names, title=f"ROC-AUC — {best_model_name}")

#%% (cell 114)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(y_true, y_pred, class_names, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig = plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.colorbar()
    plt.tight_layout()
    plt.show()
    return cm

# Example:
cm = plot_confusion_matrix(y_true, y_pred, class_names=label_names,
                           title=f"Confusion Matrix — {best_model_name}")

#%% (cell 115)
# --- Attention-only: confusion matrix + report + error analysis CSV ---

# Make sure the Attention-only model exists and has best weights loaded (from your earlier Attention-only training cell)
y_true_attn, y_pred_attn, probs_attn = predict_neural_model(model_attn_only, test_loader, device)

from evaluation.confusion_matrix import confusion_and_report
from evaluation.classwise_analysis import classwise_metrics
from evaluation.error_analysis import build_error_table

cm_attn, report_attn = confusion_and_report(y_true_attn, y_pred_attn, label_names=label_names)
print("=== Attention-only Classification Report ===")
print(report_attn)
print("=== Attention-only Confusion Matrix ===")
print(cm_attn)

rows_attn = classwise_metrics(y_true_attn, y_pred_attn, label_names=label_names)
print("Attention-only classwise preview:", rows_attn[:2])

err_df_attn = build_error_table(
    texts=test_texts,
    y_true=y_true_attn,
    y_pred=y_pred_attn,
    label_names=label_names,
    probs=probs_attn
)

err_df_attn.to_csv("error_analysis_attn_only.csv", index=False)
print("✅ Saved: error_analysis_attn_only.csv")

#%% (cell 116)
# --- CNN-only: confusion matrix + report + error analysis CSV ---

# Make sure the CNN-only model exists and has best weights loaded (from your earlier CNN-only training cell)
y_true_cnn, y_pred_cnn, probs_cnn = predict_neural_model(model_cnn_only, test_loader, device)

from evaluation.confusion_matrix import confusion_and_report
from evaluation.classwise_analysis import classwise_metrics
from evaluation.error_analysis import build_error_table

cm_cnn, report_cnn = confusion_and_report(y_true_cnn, y_pred_cnn, label_names=label_names)
print("=== CNN-only Classification Report ===")
print(report_cnn)
print("=== CNN-only Confusion Matrix ===")
print(cm_cnn)

rows_cnn = classwise_metrics(y_true_cnn, y_pred_cnn, label_names=label_names)
print("CNN-only classwise preview:", rows_cnn[:2])

err_df_cnn = build_error_table(
    texts=test_texts,
    y_true=y_true_cnn,
    y_pred=y_pred_cnn,
    label_names=label_names,
    probs=probs_cnn
)

err_df_cnn.to_csv("error_analysis_cnn_only.csv", index=False)
print("✅ Saved: error_analysis_cnn_only.csv")

#%% [markdown] (cell 117)
# ### (Note)
# This cell previously contained an incomplete hyperparameter tuning draft for weighted hybrid models.
# 
# A complete, runnable tuning approach is provided later in the notebook (GridSearch for TF-IDF and weighted tuning function for neural hybrids).

#%% [markdown] (cell 118)
# ## Learning Curves (Training/Validation Loss + Validation Macro-F1)
# Run after training models (history variables exist).

#%% (cell 119)
import os
import matplotlib.pyplot as plt

def plot_learning_curves(history, model_name="model", save=False, out_dir="learning_curves"):
    """
    Plots training/validation loss (and any other metrics found) from a history dict.

    Works with histories that are:
    - dict with keys like: 'train_loss', 'val_loss', 'train_acc', 'val_acc', 'train_f1', 'val_f1', 'macro_f1', etc.
    - OR an object with attribute `.history` that is such a dict.
    """

    # If history is an object with a .history attribute, use it
    if hasattr(history, "history") and isinstance(history.history, dict):
        history = history.history

    if not isinstance(history, dict):
        raise ValueError("history must be a dict (or an object with a .history dict).")

    os.makedirs(out_dir, exist_ok=True)

    # Helper to safely get metric arrays
    def get_key(*keys):
        for k in keys:
            if k in history:
                return k, history[k]
        return None, None

    # Always try to plot loss
    loss_key_train, train_loss = get_key("train_loss", "loss_train", "train_losses")
    loss_key_val, val_loss = get_key("val_loss", "valid_loss", "loss_val", "val_losses")

    plt.figure()
    plotted_any = False

    if train_loss is not None:
        plt.plot(train_loss, label=loss_key_train)
        plotted_any = True
    if val_loss is not None:
        plt.plot(val_loss, label=loss_key_val)
        plotted_any = True

    if plotted_any:
        plt.title(f"Loss Curves - {model_name}")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        if save:
            path = os.path.join(out_dir, f"{model_name}_loss.png".replace(" ", "_"))
            plt.savefig(path, bbox_inches="tight")
        plt.show()
    else:
        plt.close()
        print(f"[{model_name}] No loss keys found in history. Available keys: {list(history.keys())}")

    # Try to plot some common metrics if present
    metric_pairs = [
        (("train_acc", "accuracy_train"), ("val_acc", "accuracy_val"), "Accuracy"),
        (("train_f1", "f1_train"), ("val_f1", "f1_val"), "F1"),
        (("train_macro_f1",), ("val_macro_f1", "macro_f1"), "Macro F1"),
    ]

    for train_keys, val_keys, title in metric_pairs:
        t_key, t_vals = get_key(*train_keys)
        v_key, v_vals = get_key(*val_keys)

        if t_vals is None and v_vals is None:
            continue

        plt.figure()
        if t_vals is not None:
            plt.plot(t_vals, label=t_key)
        if v_vals is not None:
            plt.plot(v_vals, label=v_key)

        plt.title(f"{title} Curves - {model_name}")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.legend()
        plt.grid(True)

        if save:
            path = os.path.join(out_dir, f"{model_name}_{title}.png".replace(" ", "_"))
            plt.savefig(path, bbox_inches="tight")
        plt.show()

#%% (cell 120)

# ---- Plot learning curves for models that were trained with history ----
histories = []
for name, var in [
    ("BiLSTM-only", "history_model_bilstm"),
    ("Attention-only", "history_model_attn_only"),
    ("CNN-only", "history_model_cnn_only"),
    ("CNN+BiLSTM (No Attention)", "history_model_no_attn"),
    ("BiLSTM+Attention (No CNN)", "history_model_no_cnn"),
    ("Full Model (CNN+BiLSTM+Attention)", "history_full_model"),
]:
    if var in globals():
        histories.append((name, globals()[var]))

print("Found histories:", [n for n,_ in histories])

for n,h in histories:
    plot_learning_curves(h, model_name=n, save=True)

#%% [markdown] (cell 121)
# ## Confusion Matrix Diagram + ROC-AUC Curves
# Run after you have predictions (y_true, y_pred, probs) for the best model.

#%% (cell 122)
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix_diagram(y_true, y_pred, class_names, title="Confusion Matrix", save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.colorbar()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
        print("✅ Saved:", save_path)
    plt.show()
    return cm

#%% (cell 123)
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

def plot_multiclass_roc_auc(y_true, probs, class_names, title="ROC Curves (OvR)", save_path=None):
    n_classes = probs.shape[1]
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    plt.figure()
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
        print("✅ Saved:", save_path)
    plt.show()

#%% [markdown] (cell 124)
# ## Attention Visualisation (Explainability)
# Use with the attention-based model (e.g., full model) to show top attended tokens.

#%% (cell 125)
import numpy as np
import torch

def show_attention_for_text(model, text, vocab, max_len=100, top_k=10):
    model.eval()
    ids = encode_text(text, vocab, max_len=max_len)
    x = torch.tensor([ids], dtype=torch.long).to(next(model.parameters()).device)

    with torch.no_grad():
        outputs = model(x)
        if isinstance(outputs, (tuple, list)) and len(outputs) == 2:
            logits, attn = outputs
        else:
            print("This model does not return attention weights.")
            return

        pred = int(torch.argmax(logits, dim=1).item())
        attn = attn.squeeze(0).detach().cpu().numpy()  # (seq_len,)

    # reconstruct tokens
    inv_vocab = {v:k for k,v in vocab.items()}
    tokens = [inv_vocab.get(i, "<UNK>") for i in ids]
    pairs = [(tok, float(w)) for tok, w in zip(tokens, attn) if tok not in ("<PAD>",)]

    pairs_sorted = sorted(pairs, key=lambda x: x[1], reverse=True)[:top_k]
    print("Text:", text)
    print("Top attended tokens:")
    for tok,w in pairs_sorted:
        print(f"  {tok:>15s} : {w:.4f}")
    return pred, pairs_sorted

print("✅ Attention visualisation helper ready.")

#%% [markdown] (cell 126)
# ## Saving Artifacts + Inference Pipeline
# Save reproducibility artifacts and run CSV inference for the final system demo.

#%% (cell 127)
import os, json, shutil
os.makedirs("artifacts", exist_ok=True)

def save_artifacts(best_ckpt_path, vocab, label_names, config, results_df=None):
    # vocab + labels + config
    with open("artifacts/vocab.json", "w") as f:
        json.dump(vocab, f)
    with open("artifacts/labels.json", "w") as f:
        json.dump([str(x) for x in list(label_names)], f)
    with open("artifacts/config.json", "w") as f:
        json.dump(config, f, indent=2)

    # checkpoint
    if best_ckpt_path and os.path.exists(best_ckpt_path):
        shutil.copy(best_ckpt_path, "artifacts/best_model.pt")

    # results table
    if results_df is not None:
        results_df.to_csv("artifacts/results_table.csv", index=False)
        results_df.to_csv("results_table.csv", index=False)

    print("✅ Artifacts saved to artifacts/")

print("✅ save_artifacts() ready.")

#%% [markdown] (cell 128)
# ## Inference & Exported Artefacts
# 
# Loads the saved artefacts (best model checkpoint, vocab, labels, config) and provides a clean CSV inference utility for new/unseen data.

#%% [markdown] (cell 129)
# Loads saved artefacts and runs inference on new CSV files, exporting predictions and model assets.

#%% (cell 130)
import json
import pandas as pd
import torch
import numpy as np

def load_artifacts():
    with open("artifacts/vocab.json","r") as f:
        vocab_loaded = json.load(f)
    with open("artifacts/labels.json","r") as f:
        labels_loaded = json.load(f)
    with open("artifacts/config.json","r") as f:
        config_loaded = json.load(f)
    return vocab_loaded, labels_loaded, config_loaded

def predict_csv(input_csv_path, text_column, output_csv_path="predictions.csv"):
    vocab_loaded, labels_loaded, config_loaded = load_artifacts()
    device = get_device()

    # Create a dummy embedding init; trained weights will be loaded from checkpoint
    vocab_size = int(config_loaded["vocab_size"])
    embedding_dim = int(config_loaded["embedding_dim"])
    dummy_embedding = torch.zeros((vocab_size, embedding_dim), dtype=torch.float32)

    from models.emotion_classifier import EmotionClassifier
    model = EmotionClassifier(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        embedding_matrix=dummy_embedding,
        num_filters=config_loaded["num_filters"],
        kernel_sizes=config_loaded["kernel_sizes"],
        lstm_hidden_dim=config_loaded["lstm_hidden_dim"],
        lstm_layers=config_loaded["lstm_layers"],
        num_classes=len(labels_loaded),
        dropout=config_loaded["dropout"]
    ).to(device)

    model.load_state_dict(torch.load("artifacts/best_model.pt", map_location=device))
    model.eval()

    df = pd.read_csv(input_csv_path)
    if text_column not in df.columns:
        raise KeyError(f"Column '{text_column}' not found. Available: {list(df.columns)}")

    texts = df[text_column].astype(str).tolist()
    preds = []
    confs = []

    with torch.no_grad():
        for t in texts:
            ids = encode_text(t, vocab_loaded, max_len=int(config_loaded["max_len"]))
            x = torch.tensor([ids], dtype=torch.long).to(device)
            logits, _ = model(x)
            p = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
            pred_idx = int(np.argmax(p))
            preds.append(labels_loaded[pred_idx])
            confs.append(float(p[pred_idx]))

    df["predicted_emotion"] = preds
    df["predicted_confidence"] = confs
    df.to_csv(output_csv_path, index=False)
    print("✅ Saved:", output_csv_path)
    return df.head()

print("✅ Inference pipeline ready: predict_csv(input_csv_path, text_column)")

#%% [markdown] (cell 131)
# 
# ## Final evaluation figures (Best Model)
# 
# This section produces dissertation-ready figures:
# - Learning curves (loss + macro-F1)
# - Confusion matrix heatmap
# - ROC-AUC (multi-class OvR) curves + macro/micro AUC
# - Attention visualisation (heatmap + top tokens)

#%% (cell 132)

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import label_binarize

os.makedirs("figures", exist_ok=True)

def ensure_best_predictions():
    """Ensure y_true, y_pred, probs exist for the best model."""
    if "best_model_name" not in globals():
        raise NameError("best_model_name not found. Run the results table cell first.")
    if "y_true" in globals() and "y_pred" in globals() and "probs" in globals():
        return y_true, y_pred, probs

    # Default: evaluate the Full Model because it supports attention and is your proposed architecture.
    if "full_model" not in globals():
        raise NameError("full_model not found. Run the model training cells first.")

    # If you saved a best checkpoint path somewhere, load it. Otherwise load full_best.pt if available.
    ckpt = None
    # common patterns
    for cand in ["full_best.pt", "full_model_best.pt", "best_model.pt"]:
        if os.path.exists(cand):
            ckpt = cand
            break

    if ckpt is not None:
        full_model.load_state_dict(torch.load(ckpt, map_location=device))
        print("✅ Loaded checkpoint:", ckpt)
    else:
        print("⚠️ No checkpoint file found; using current in-memory weights.")

    yt, yp, pr = predict_neural_model(full_model, test_loader, device)
    return yt, yp, pr

# compute (or reuse) best predictions
y_true, y_pred, probs = ensure_best_predictions()

print("✅ Best predictions ready:", probs.shape, "classes")

#%% [markdown] (cell 133)
# ### Learning curves (Loss + Macro-F1)

#%% (cell 134)

# Plot learning curves for the best neural model history (prefer full model history if available)
best_history = None
best_history_name = None

# Prefer full model curve (proposed model)
if "history_full_model" in globals():
    best_history = history_full_model
    best_history_name = "Full Model (CNN+BiLSTM+Attention)"
elif "history_model_bilstm" in globals():
    best_history = history_model_bilstm
    best_history_name = "BiLSTM-only"

if best_history is None:
    print("⚠️ No history_* variable found. Make sure you trained at least one neural model with train_with_history().")
else:
    # Loss curves (train vs val)
    plt.figure()
    plt.plot(best_history["train_loss"], label="train_loss")
    plt.plot(best_history["val_loss"], label="val_loss")
    plt.title(f"{best_history_name} — Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    path1 = f"figures/{best_history_name.replace(' ', '_')}_loss_curve.png"
    plt.savefig(path1, dpi=200)
    plt.show()
    print("✅ Saved:", path1)

    # Macro-F1 curve
    plt.figure()
    plt.plot(best_history["val_macro_f1"], label="val_macro_f1")
    plt.title(f"{best_history_name} — Validation Macro-F1")
    plt.xlabel("Epoch")
    plt.ylabel("Macro-F1")
    plt.legend()
    plt.tight_layout()
    path2 = f"figures/{best_history_name.replace(' ', '_')}_val_macro_f1_curve.png"
    plt.savefig(path2, dpi=200)
    plt.show()
    print("✅ Saved:", path2)

#%% [markdown] (cell 135)
# ### Confusion matrix diagram (heatmap)

#%% (cell 136)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
plt.imshow(cm)
plt.title(f"Confusion Matrix — {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.xticks(range(len(label_names)), label_names, rotation=45, ha="right")
plt.yticks(range(len(label_names)), label_names)
plt.colorbar()
plt.tight_layout()
cm_path = f"figures/confusion_matrix_{best_model_name.replace(' ', '_')}.png"
plt.savefig(cm_path, dpi=200)
plt.show()
print("✅ Saved:", cm_path)

#%% [markdown] (cell 137)
# ### ROC-AUC (multi-class OvR)

#%% (cell 138)

from sklearn.metrics import roc_curve, auc

n_classes = probs.shape[1]
y_bin = label_binarize(y_true, classes=list(range(n_classes)))

# Macro/micro AUC summary (numeric)
try:
    macro_auc = roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")
    micro_auc = roc_auc_score(y_bin, probs, average="micro", multi_class="ovr")
    print(f"✅ ROC-AUC (macro, ovr): {macro_auc:.4f}")
    print(f"✅ ROC-AUC (micro, ovr): {micro_auc:.4f}")
except Exception as e:
    print("⚠️ roc_auc_score failed:", e)

# Per-class ROC curves
plt.figure(figsize=(8,6))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{label_names[i]} (AUC={roc_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
plt.title(f"ROC Curves (OvR) — {best_model_name}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
roc_path = f"figures/roc_auc_{best_model_name.replace(' ', '_')}.png"
plt.savefig(roc_path, dpi=200)
plt.show()
print("✅ Saved:", roc_path)

#%% [markdown] (cell 139)
# ## Inference API (reusable functions for demo/report)

#%% (cell 140)

import numpy as np
import torch

def predict_emotion(text: str, model=None, return_attention=True):
    """Predict emotion for a single text. Returns (label_name, probs, attention(optional))."""
    if model is None:
        if "full_model" not in globals():
            raise NameError("full_model not found. Train/load your model first.")
        model = full_model

    model.eval()
    t = preprocess_text(text)
    ids = encode_text(t, vocab, max_len=MAX_LEN)
    x = torch.tensor([ids], dtype=torch.long).to(device)

    with torch.no_grad():
        logits, attn = model(x)
        p = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_idx = int(np.argmax(p))
        pred_label = label_names[pred_idx]
        if return_attention:
            return pred_label, p, attn
        return pred_label, p, None

def predict_batch(text_list, model=None):
    """Batch prediction. Returns list of predicted label names and probability matrix."""
    if model is None:
        model = full_model
    model.eval()

    ids_batch = [encode_text(preprocess_text(t), vocab, max_len=MAX_LEN) for t in text_list]
    x = torch.tensor(ids_batch, dtype=torch.long).to(device)

    with torch.no_grad():
        logits, attn = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1).tolist()

    return [label_names[i] for i in preds], probs

print("✅ Inference functions ready: predict_emotion(text), predict_batch(list_of_texts)")

#%% [markdown] (cell 141)
# ## Attention visualisation (token-level heatmap + top tokens)

#%% [markdown] (cell 142)
# 
# ## Hyperparameter tuning summary (Narrative)
# 
# **Why Macro‑F1?**  
# Your dataset is multi‑class and imbalanced (some emotions appear far less than others). Accuracy can look high even if the model fails on rare emotions. Macro‑F1 treats each class equally, so it is the fairest objective for tuning.
# 
# ### Baseline (TF‑IDF + Logistic Regression)
# Tuned parameters typically include:
# - `ngram_range` (captures phrases)
# - `max_features` / `min_df` (controls vocabulary size and noise)
# - `C` (regularization strength)
# - `class_weight` (imbalance handling)
# 
# ### Neural models
# We tune capacity + regularization + optimization stability:
# - learning rate, weight decay
# - dropout
# - CNN filters and kernel sizes
# - LSTM hidden size / layers
# - early stopping to prevent overfitting
# 
# **Selection rule:** best validation macro‑F1, then report test performance once.

#%% [markdown] (cell 143)
# ## Final Consolidated Requirements Implementation (25-Epoch, Normalised Metrics)
# 
# This section **re-trains and re-evaluates every model for exactly 25 epochs** (no early stopping truncation), produces **normalised confusion matrices** for each model, plots **25-epoch loss/accuracy learning curves**, and generates **multi-class ROC–AUC** curves (OvR) for each model. It then **selects the best model** using a balanced set of criteria and re-presents the required figures for that best model.
# 
# > **Important:** This section assumes the earlier cells have already created: `train_loader`, `val_loader`, `test_loader`, `vocab_size`, `embedding_dim`, `embedding_matrix`, and `label_names`. If any are missing, the checks below will raise a clear error.

#%% (cell 144)

def save_fig(fig, filename):
    out = FIG_DIR / filename
    fig.savefig(out, dpi=CFG.FIG_DPI, bbox_inches="tight")
    print("Saved:", out)

def plot_loss_curves(history, title, filename):
    epochs = np.arange(1, CFG.EPOCHS + 1)
    fig = plt.figure(figsize=(7,4.2))
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlim(1, CFG.EPOCHS)
    plt.xticks([1,5,10,15,20,25])
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_fig(fig, filename)
    plt.show()

def plot_accuracy_curves(history, title, filename):
    epochs = np.arange(1, CFG.EPOCHS + 1)
    fig = plt.figure(figsize=(7,4.2))
    plt.plot(epochs, history["train_acc"], label="train_acc")
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.xlim(1, CFG.EPOCHS)
    plt.xticks([1,5,10,15,20,25])
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_fig(fig, filename)
    plt.show()

def plot_normalised_confusion_matrix(y_true, y_pred, title, filename):
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig = plt.figure(figsize=(6.2,5.2))
    plt.imshow(cm, interpolation="nearest", vmin=0.0, vmax=1.0)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(LABEL_NAMES))
    plt.xticks(tick_marks, LABEL_NAMES, rotation=45, ha="right")
    plt.yticks(tick_marks, LABEL_NAMES)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")

    thresh = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, f"{cm[i, j]:.2f}",
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    save_fig(fig, filename)
    plt.show()
    return cm

def roc_auc_multiclass(y_true, y_prob):
    y_bin = label_binarize(y_true, classes=list(range(CFG.NUM_CLASSES)))
    fpr, tpr, roc_auc = {}, {}, {}
    per_class = {}
    for i in range(CFG.NUM_CLASSES):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        per_class[LABEL_NAMES[i]] = roc_auc[i]

    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), y_prob.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(CFG.NUM_CLASSES)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(CFG.NUM_CLASSES):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= CFG.NUM_CLASSES
    fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    return per_class, roc_auc["macro"], roc_auc["micro"], (fpr, tpr, roc_auc)

def plot_roc_curves(y_true, y_prob, title, filename):
    per_class, macro_auc, micro_auc, pack = roc_auc_multiclass(y_true, y_prob)
    fpr, tpr, roc_auc = pack

    fig = plt.figure(figsize=(7,5))
    for i in range(CFG.NUM_CLASSES):
        plt.plot(fpr[i], tpr[i], label=f"{LABEL_NAMES[i]} (AUC={roc_auc[i]:.3f})")
    plt.plot(fpr["macro"], tpr["macro"], linestyle="--", label=f"macro (AUC={roc_auc['macro']:.3f})")
    plt.plot(fpr["micro"], tpr["micro"], linestyle=":", label=f"micro (AUC={roc_auc['micro']:.3f})")
    plt.plot([0,1], [0,1], linestyle="--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title + "\n(ROC computed from best checkpoint after full 25-epoch training)")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(True, alpha=0.25)
    save_fig(fig, filename)
    plt.show()

    return per_class, macro_auc, micro_auc

#%% (cell 145)

results = []
artifacts = {}  # store histories/preds for final re-plots

# 4a) Handle TFIDF+LogReg baseline if present
if any(name=="TFIDF+LogReg" for name,_ in models_to_run):
    y_true_lr = y_test
    probs_lr = logreg_clf.predict_proba(X_test_tfidf)
    y_pred_lr = np.argmax(probs_lr, axis=1)

    report = classification_report(y_true_lr, y_pred_lr, target_names=label_names, digits=4)
    print("=== TFIDF+LogReg Classification Report ===")
    print(report)

    plot_normalised_confusion(
        y_true_lr, y_pred_lr,
        title="Normalised Confusion Matrix — TFIDF+LogReg",
        savepath="figures_final/cm_tfidf_logreg_norm.png"
    )
    per_class_auc, macro_auc = plot_multiclass_roc(
        y_true_lr, probs_lr,
        title="ROC–AUC (OvR) — TFIDF+LogReg",
        savepath="figures_final/roc_tfidf_logreg.png"
    )

    results.append({
        "model": "TFIDF+LogReg",
        "test_acc": float((y_pred_lr==y_true_lr).mean()),
        "macro_auc_ovr": float(macro_auc),
        "notes": "baseline"
    })
    artifacts["TFIDF+LogReg"] = dict(y_true=y_true_lr, y_pred=y_pred_lr, probs=probs_lr)

# 4b) Neural models: train exactly 25 epochs each, then evaluate
for name, model_cls in models_to_run:
    if name == "TFIDF+LogReg":
        continue

    print("\n" + "="*90)
    print(f"Training {name} for 25 epochs (fixed)")
    print("="*90)

    # Conservative defaults; you can optionally override per-model
    lr = 1e-3
    wd = 1e-2

    # Instantiate: each class in your notebook typically uses (vocab_size, embedding_dim, embedding_matrix, ...)
    # We try a few common signatures safely.
    try:
        model = model_cls(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            embedding_matrix=embedding_matrix,
            num_classes=len(label_names),
            dropout=0.35
        )
    except TypeError:
        model = model_cls(vocab_size, embedding_dim, embedding_matrix, num_classes=len(label_names))

    model, history = train_full_25(model, train_loader, val_loader, epochs=25, lr=lr, wd=wd)

    # Plot full 25-epoch curves (Requirement #2, #3, #4)
    plot_loss_curves(history, f"Loss Curves — {name} (25 epochs)", f"figures_final/loss_{name}.png")
    plot_acc_curves(history, f"Accuracy Curves — {name} (25 epochs)", f"figures_final/acc_{name}.png")

    # Evaluate on test (Requirement #1, #5)
    y_true, y_pred, probs = predict_probs(model, test_loader)

    plot_normalised_confusion(
        y_true, y_pred,
        title=f"Normalised Confusion Matrix — {name}",
        savepath=f"figures_final/cm_{name}_norm.png"
    )

    per_class_auc, macro_auc = plot_multiclass_roc(
        y_true, probs,
        title=f"ROC–AUC (OvR) — {name}",
        savepath=f"figures_final/roc_{name}.png"
    )

    report = classification_report(y_true, y_pred, target_names=label_names, digits=4)
    print("=== Classification Report ===")
    print(report)

    test_acc = float((y_pred == y_true).mean())
    results.append({
        "model": name,
        "test_acc": test_acc,
        "macro_auc_ovr": float(macro_auc),
        "final_val_loss": float(history["val_loss"][-1]),
        "final_val_acc": float(history["val_acc"][-1])
    })
    artifacts[name] = dict(history=history, y_true=y_true, y_pred=y_pred, probs=probs, report=report, macro_auc=macro_auc, per_class_auc=per_class_auc)

results_df = pd.DataFrame(results).sort_values(by=["test_acc","macro_auc_ovr"], ascending=False)
results_df

#%% (cell 146)
print(embedding_dim)
print(len(train_loader))

#%% (cell 147)

# Save a clean results table for dissertation reporting
results_df.to_csv("figures_final/model_comparison_table.csv", index=False)
print("✅ Saved: figures_final/model_comparison_table.csv")

#%% [markdown] (cell 148)
# ### Best Model Selection and Final Presentation
# 
# The best model is selected using a composite view of: **test accuracy**, **macro ROC–AUC (OvR)**, and **validation loss/accuracy**, then all required best-model plots are re-presented clearly.

#%% (cell 149)

# -----------------------------
# 5) Best model selection
# -----------------------------
# Prefer highest test_acc; break ties with macro_auc_ovr; as a soft tie-breaker prefer lower final_val_loss.
candidate = results_df.copy()
# Remove baseline from best-model competition if you want novelty to focus on neural models.
# candidate = candidate[candidate["model"]!="TFIDF+LogReg"].copy()

candidate["final_val_loss"] = candidate.get("final_val_loss", np.nan)
candidate = candidate.sort_values(by=["test_acc","macro_auc_ovr","final_val_loss"], ascending=[False,False,True])

best_model_name = candidate.iloc[0]["model"]
print("🏆 Best model selected:", best_model_name)

best = artifacts[best_model_name]

# -----------------------------
# 6) Re-present best-model figures (Requirements #1, #4, #5, #6)
# -----------------------------
if "history" in best:
    plot_loss_curves(best["history"], f"[BEST] Loss Curves — {best_model_name} (25 epochs)", f"figures_final/BEST_loss_{best_model_name}.png")
    plot_acc_curves(best["history"], f"[BEST] Accuracy Curves — {best_model_name} (25 epochs)", f"figures_final/BEST_acc_{best_model_name}.png")

plot_normalised_confusion(
    best["y_true"], best["y_pred"],
    title=f"[BEST] Normalised Confusion Matrix — {best_model_name}",
    savepath=f"figures_final/BEST_cm_{best_model_name}_norm.png"
)

_aucs, _macro_auc = plot_multiclass_roc(
    best["y_true"], best["probs"],
    title=f"[BEST] ROC–AUC (OvR) — {best_model_name}",
    savepath=f"figures_final/BEST_roc_{best_model_name}.png"
)

print("\n=== [BEST] Classification Report ===")
print(best.get("report","(report not stored)"))
print(f"\n[BEST] macro ROC–AUC (OvR): {_macro_auc:.4f}")
