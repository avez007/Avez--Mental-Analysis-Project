import torch
import torch.nn as nn
from .layers import MeanAttention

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
