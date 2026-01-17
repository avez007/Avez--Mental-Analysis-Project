import re
import pandas as pd
import numpy as np
import torch
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from config import CFG, EMOTION_ID2NAME

# --- Tokenization ---
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\s]")

def simple_tokenize(text: str):
    return TOKEN_RE.findall(str(text).lower())

def preprocess_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s\.!\?,;:'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def build_vocab(texts, min_freq=2):
    counter = Counter()
    for t in texts:
        counter.update(simple_tokenize(t))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for tok, c in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
        if c >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab

def encode_text(text, vocab, max_len):
    toks = simple_tokenize(text)
    ids = [vocab.get(tok, vocab["<UNK>"]) for tok in toks][:max_len]
    if len(ids) < max_len:
        ids += [vocab["<PAD>"]] * (max_len - len(ids))
    return np.asarray(ids, dtype=np.int64)

# --- Dataset ---
class TextDataset(Dataset):
    def __init__(self, df, vocab, max_len):
        texts = df[CFG.TEXT_COL].astype(str).tolist()
        self.y = torch.as_tensor(df["label_id"].values, dtype=torch.long)
        
        # Pre-encode all texts
        x_arr = np.stack([encode_text(t, vocab, max_len) for t in texts]).astype(np.int64)
        self.x = torch.from_numpy(x_arr)

    def __len__(self):
        return int(self.y.numel())

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

    def __repr__(self):
        return f"TextDataset(len={len(self)}, x_shape={self.x.shape}, y_sum={self.y.sum().item()})"

    def to_dict(self):
        return {"id": self.__repr__()}



def load_data(cfg):
    df = pd.read_csv(cfg.DATA_PATH)
    # Basic validation
    if cfg.TEXT_COL not in df.columns or cfg.LABEL_COL not in df.columns:
        raise ValueError(f"Columns {cfg.TEXT_COL}/{cfg.LABEL_COL} missing.")
    
    df = df.dropna(subset=[cfg.TEXT_COL, cfg.LABEL_COL])
    
    # Label encoding
    label_names = sorted(df[cfg.LABEL_COL].astype(str).unique().tolist())
    label_to_id = {lab: i for i, lab in enumerate(label_names)}
    df["label_id"] = df[cfg.LABEL_COL].astype(str).map(label_to_id)
    
    # Split
    train_df, test_df = train_test_split(df, test_size=cfg.TEST_SIZE, random_state=cfg.SEED, stratify=df["label_id"])
    val_size_rel = cfg.VAL_SIZE / (1.0 - cfg.TEST_SIZE)
    train_df, val_df = train_test_split(train_df, test_size=val_size_rel, random_state=cfg.SEED, stratify=train_df["label_id"])
    
    return train_df, val_df, test_df, label_to_id, label_names

def make_loaders(train_ds, val_ds, test_ds, batch_size, num_workers=0):
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader
