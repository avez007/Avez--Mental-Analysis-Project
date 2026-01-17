import torch
import torch.nn as nn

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
