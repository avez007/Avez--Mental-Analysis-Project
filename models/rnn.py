import torch
import torch.nn as nn
import torch.nn.functional as F
from .layers import MeanAttention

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
