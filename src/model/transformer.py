"""完整的 Transformer Encoder-Decoder 翻译网络。"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from src.model.attention import (causal_mask, decoder_self_attention_mask,
                                 padding_mask)
from src.model.decoder import Decoder
from src.model.encoder import Encoder


@dataclass
class TransformerConfig:
    vocab_size: int = 8000
    d_model: int = 256
    num_heads: int = 4
    encoder_layers: int = 3
    decoder_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.1
    max_length: int = 128
    pad_id: int = 0

    def to_dict(self):
        return asdict(self)


class Transformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config.vocab_size, config.d_model, config.num_heads,
                               config.encoder_layers, config.d_ff, config.dropout,
                               config.max_length, config.pad_id)
        self.decoder = Decoder(config.vocab_size, config.d_model, config.num_heads,
                               config.decoder_layers, config.d_ff, config.dropout,
                               config.max_length, config.pad_id)
        self.output_projection = nn.Linear(config.d_model, config.vocab_size)

    def encode(self, source_ids):
        return self.encoder(source_ids, padding_mask(source_ids, self.config.pad_id))

    def decode(self, target_ids, memory, source_ids):
        target_mask = decoder_self_attention_mask(target_ids, self.config.pad_id)
        cross_mask = padding_mask(source_ids, self.config.pad_id)
        values = self.decoder(target_ids, memory, target_mask, cross_mask)
        return self.output_projection(values)

    def forward(self, source_ids, target_ids):
        memory = self.encode(source_ids)
        return self.decode(target_ids, memory, source_ids)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
