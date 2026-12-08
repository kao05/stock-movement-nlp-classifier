import torch
import torch.nn as nn

class WordAttention(nn.Module):
    """Atención lineal: e_t = W h_t + b, softmax enmascarado, suma ponderada."""
    def __init__(self, hidden):
        super().__init__()
        self.score = nn.Linear(hidden, 1)

    def forward(self, H, mask):                      # H: [N,L,H]  mask: [N,L] (True = token real)
        e = self.score(H).squeeze(-1).masked_fill(~mask, float("-inf"))
        a = torch.softmax(e, dim=-1)                 # pesos de padding = 0
        v = (a.unsqueeze(-1) * H).sum(dim=1)         # [N,H]
        return v, a

class LSTMAttentionClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=64, hidden=128, dropout=0.3, pad_idx=0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=1, batch_first=True, bidirectional=False)
        self.attn = WordAttention(hidden)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, input_ids, token_mask, tweet_mask, return_attn=False):
        B, K, L = input_ids.shape
        ids = input_ids[tweet_mask]                  # [N,L]: solo tweets válidos (sin tweets de padding)
        mask = token_mask[tweet_mask]                # [N,L]
        H, _ = self.lstm(self.drop(self.emb(ids)))   # todos los estados ocultos
        v, a = self.attn(H, mask)                    # un vector por tweet
        gidx = torch.arange(B, device=input_ids.device).unsqueeze(1).expand(B, K)[tweet_mask]
        z = torch.zeros(B, v.size(1), device=v.device, dtype=v.dtype).index_add_(0, gidx, v)
        z = z / tweet_mask.sum(1, keepdim=True).clamp(min=1)     # promedio de tweets válidos
        logit = self.fc(self.drop(z)).squeeze(-1)    # [B]
        return (logit, a, gidx) if return_attn else logit