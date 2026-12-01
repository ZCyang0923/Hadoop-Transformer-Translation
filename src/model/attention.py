"""Scaled dot-product 与 Multi-Head Attention，以及三类常用 Mask。"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def padding_mask(token_ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """返回 [batch, 1, 1, key_length]，True 表示屏蔽 PAD key。"""
    return token_ids.eq(pad_id)[:, None, None, :]


def causal_mask(length: int, device=None) -> torch.Tensor:
    """返回 [1, 1, length, length] 上三角 mask，True 表示屏蔽未来 token。"""
    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)[None, None]


def decoder_self_attention_mask(token_ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """组合目标端 PAD key mask 与 causal mask。"""
    return padding_mask(token_ids, pad_id) | causal_mask(token_ids.size(1), token_ids.device)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
        if mask is not None:
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        return torch.matmul(weights, value), weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model 必须能被 num_heads 整除")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.output = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, values):
        batch, length, _ = values.shape
        return values.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q = self._split_heads(self.query(query))
        k = self._split_heads(self.key(key))
        v = self._split_heads(self.value(value))
        context, weights = self.attention(q, k, v, mask)
        context = context.transpose(1, 2).contiguous().view(query.size(0), query.size(1), -1)
        return self.dropout(self.output(context)), weights
