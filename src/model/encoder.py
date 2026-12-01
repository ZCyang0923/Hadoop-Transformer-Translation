"""Transformer Encoder：双向自注意力和逐位置前馈网络。"""

from __future__ import annotations

import torch.nn as nn

from src.model.attention import MultiHeadAttention
from src.model.embedding import TokenEmbedding
from src.model.positional_encoding import PositionalEncoding


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                          nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values, self_mask=None):
        attended, _ = self.attention(values, values, values, self_mask)
        values = self.norm1(values + self.dropout(attended))
        fed = self.feed_forward(values)
        return self.norm2(values + self.dropout(fed))


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, num_heads: int = 4,
                 num_layers: int = 3, d_ff: int = 512, dropout: float = 0.1,
                 max_length: int = 128, pad_id: int = 0):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model, pad_id)
        self.position = PositionalEncoding(d_model, dropout, max_length)
        self.layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout)
                                     for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, token_ids, self_mask=None):
        values = self.position(self.embedding(token_ids))
        for layer in self.layers:
            values = layer(values, self_mask)
        return self.norm(values)
