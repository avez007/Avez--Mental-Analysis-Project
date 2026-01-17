import torch
import torch.nn as nn
import torch.nn.functional as F

class MeanAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, 1)

    def forward(self, h, mask):
        # h: [B, T, H]
        # mask: [B, T]
        scores = self.proj(h).squeeze(-1)          # [B,T]
        scores = scores.masked_fill(mask == 0, -1e9)
        w = torch.softmax(scores, dim=-1)          # [B,T]
        ctx = torch.sum(h * w.unsqueeze(-1), dim=1) # [B, H]
        return ctx, w

class BiLSTMOnlyClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=128, lstm_hidden_dim=128, lstm_layers=1, dropout=0.3, embedding_matrix=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if embedding_matrix is not None:
             # Handle tensor or numpy
             if isinstance(embedding_matrix, torch.Tensor):
                 pass
             else:
                 embedding_matrix = torch.tensor(embedding_matrix, dtype=torch.float32)
             self.embedding.weight = nn.Parameter(embedding_matrix)
        
        self.lstm = nn.LSTM(embedding_dim, lstm_hidden_dim, num_layers=lstm_layers, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden_dim * 2, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        h, _ = self.lstm(emb) # [B, T, 2*H]
        # Max pooling over time for "Only" variant (no attention)
        h = h.permute(0, 2, 1) # [B, 2*H, T]
        h = F.max_pool1d(h, h.size(2)).squeeze(2)
        h = self.dropout(h)
        return self.fc(h)

class AttentionOnlyClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=128, dropout=0.3, embedding_matrix=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.attn = MeanAttention(embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        mask = (x != 0).long()
        h = self.embedding(x)
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)

class CNNOnlyClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=128, num_filters=128, kernel_sizes=(3,4,5), dropout=0.3, embedding_matrix=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embedding_dim, num_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)
        feats = []
        for conv in self.convs:
            f = F.relu(conv(emb))
            f = F.max_pool1d(f, kernel_size=f.size(2)).squeeze(2)
            feats.append(f)
        out = torch.cat(feats, dim=1)
        out = self.dropout(out)
        return self.fc(out)

class CNNAttentionOnlyClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=128, num_filters=128, kernel_sizes=(3,4,5), dropout=0.3, embedding_matrix=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        # Using same padding to try to keep length consistent for attention
        self.convs = nn.ModuleList([
             nn.Conv1d(embedding_dim, num_filters, k, padding=k//2) for k in kernel_sizes
        ])
        self.attn = MeanAttention(num_filters * len(kernel_sizes))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        mask = (x != 0).long()
        emb = self.embedding(x).transpose(1, 2)
        feats = []
        for conv in self.convs:
            f = F.relu(conv(emb)) # [B, F, T']
            # Crop to original length if padding made it longer (or shorter?)
            if f.size(2) > x.size(1):
                f = f[:, :, :x.size(1)]
            elif f.size(2) < x.size(1):
                # This happens if padding wasn't enough (e.g. even kernel). 
                # Pad end.
                pad_amt = x.size(1) - f.size(2)
                f = F.pad(f, (0, pad_amt))
            feats.append(f)
        
        h = torch.cat(feats, dim=1) # [B, F*K, T]
        h = h.transpose(1, 2) # [B, T, F*K]
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)

class CNN_BiLSTM_NoAttention(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=128, lstm_hidden_dim=128, num_filters=128, kernel_sizes=(3,4,5), lstm_layers=1, dropout=0.3, embedding_matrix=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, lstm_hidden_dim, num_layers=lstm_layers, batch_first=True, bidirectional=True)
        self.convs = nn.ModuleList([
            nn.Conv1d(lstm_hidden_dim * 2, num_filters, k) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        h, _ = self.lstm(emb)
        h = h.transpose(1, 2)
        feats = []
        for conv in self.convs:
            f = F.relu(conv(h))
            f = F.max_pool1d(f, kernel_size=f.size(2)).squeeze(2)
            feats.append(f)
        out = torch.cat(feats, dim=1)
        out = self.dropout(out)
        return self.fc(out)

class BiLSTM_Attention_NoCNN(nn.Module):
    def __init__(self, vocab_size, num_classes, embedding_dim=128, lstm_hidden_dim=128, lstm_layers=1, dropout=0.3, embedding_matrix=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, lstm_hidden_dim, num_layers=lstm_layers, batch_first=True, bidirectional=True)
        self.attn = MeanAttention(lstm_hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_hidden_dim * 2, num_classes)

    def forward(self, x):
        mask = (x != 0).long()
        emb = self.embedding(x)
        h, _ = self.lstm(emb)
        ctx, _ = self.attn(h, mask)
        ctx = self.dropout(ctx)
        return self.fc(ctx)
