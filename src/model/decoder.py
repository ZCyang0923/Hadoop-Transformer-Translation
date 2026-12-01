"""Transformer Decoder：因果自注意力、Encoder-Decoder 注意力和前馈层。"""

from __future__ import annotations

import torch.nn as nn

from src.model.attention import MultiHeadAttention
from src.model.embedding import TokenEmbedding
from src.model.positional_encoding import PositionalEncoding


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(),
                                          nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values, memory, self_mask=None, cross_mask=None):
        attended, _ = self.self_attention(values, values, values, self_mask)
        values = self.norm1(values + self.dropout(attended))
        crossed, _ = self.cross_attention(values, memory, memory, cross_mask)
        values = self.norm2(values + self.dropout(crossed))
        fed = self.feed_forward(values)
        return self.norm3(values + self.dropout(fed))


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, num_heads: int = 4,
                 num_layers: int = 3, d_ff: int = 512, dropout: float = 0.1,
                 max_length: int = 128, pad_id: int = 0):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, d_model, pad_id)
        self.position = PositionalEncoding(d_model, dropout, max_length)
        self.layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout)
                                     for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, token_ids, memory, self_mask=None, cross_mask=None):
        values = self.position(self.embedding(token_ids))
        for layer in self.layers:
            values = layer(values, memory, self_mask, cross_mask)
        return self.norm(values)
