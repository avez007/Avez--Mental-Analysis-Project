import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import MeanAttention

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
