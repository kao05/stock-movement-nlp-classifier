import torch
import torch.nn as nn
from transformers import AutoModel


class BERTweetGroupClassifier(nn.Module):
    """BERTweet por tweet (vector <s>) -> promedio de tweets válidos del grupo -> logit.
    Misma agregación y misma interfaz que LSTMAttentionClassifier."""

    def __init__(self, name="vinai/bertweet-base", dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, add_pooling_layer=False)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, input_ids, token_mask, tweet_mask):
        B, K, L = input_ids.shape
        ids = input_ids[tweet_mask]                      # [N,L] solo tweets válidos
        mask = token_mask[tweet_mask]                    # [N,L]
        v = self.encoder(input_ids=ids, attention_mask=mask.long()).last_hidden_state[:, 0]  # <s>
        gidx = torch.arange(B, device=input_ids.device).unsqueeze(1).expand(B, K)[tweet_mask]
        z = torch.zeros(B, v.size(1), device=v.device, dtype=v.dtype).index_add_(0, gidx, v)
        z = z / tweet_mask.sum(1, keepdim=True).clamp(min=1)   # promedio de tweets válidos
        return self.fc(self.drop(z)).squeeze(-1)         # [B] logits