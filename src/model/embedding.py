"""共享子词 ID 的向量嵌入。"""

from __future__ import annotations

import math

import torch.nn as nn


class TokenEmbedding(nn.Module):
    """词向量嵌入，并按 Transformer 论文约定乘以 sqrt(d_model)。"""
    def __init__(self, vocab_size: int, d_model: int, padding_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.scale = math.sqrt(d_model)

    def forward(self, token_ids):
        return self.embedding(token_ids) * self.scale
