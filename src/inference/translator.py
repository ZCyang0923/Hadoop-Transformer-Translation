"""可独立加载 checkpoint 的中英双向翻译器。"""

from __future__ import annotations

import torch

from src.inference.beam_search import beam_decode
from src.inference.greedy_search import greedy_decode, greedy_decode_batch
from src.model.transformer import Transformer, TransformerConfig
from src.tokenizer.tokenizer import SharedTokenizer
from src.training.checkpoint import load_checkpoint


class Translator:
    def __init__(self, checkpoint_path, tokenizer_path, direction: str,
                 device: str = "auto"):
        if direction not in ("en-zh", "zh-en"):
            raise ValueError("direction 必须是 en-zh 或 zh-en")
        self.direction = direction
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                                   else ("cpu" if device == "auto" else device))
        self.tokenizer = SharedTokenizer(tokenizer_path)
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model = Transformer(TransformerConfig(**checkpoint["config"])).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def translate(self, text: str, search: str = "greedy", beam_size: int = 4,
                  max_generation_length: int = 128) -> str:
        if not text.strip():
            return ""
        source_ids = self.tokenizer.encode(text.strip(), add_bos_eos=True)
        max_source = self.model.config.max_length
        if len(source_ids) > max_source:
            source_ids = source_ids[:max_source]
            source_ids[-1] = self.tokenizer.eos_id
        source = torch.tensor(source_ids, dtype=torch.long, device=self.device)
        if search == "greedy":
            output = greedy_decode(self.model, source, self.tokenizer.bos_id,
                                   self.tokenizer.eos_id, max_generation_length)
        elif search == "beam":
            output = beam_decode(self.model, source, self.tokenizer.bos_id,
                                 self.tokenizer.eos_id, beam_size, max_generation_length)
        else:
            raise ValueError("search 必须是 greedy 或 beam")
        return self.tokenizer.decode(output)

    def translate_batch(self, texts: list[str], max_generation_length: int = 128) -> list[str]:
        if not texts:
            return []
        encoded = [self.tokenizer.encode(text.strip(), add_bos_eos=True) for text in texts]
        max_source = self.model.config.max_length
        encoded = [ids[:max_source] if len(ids) <= max_source else
                   ids[:max_source - 1] + [self.tokenizer.eos_id] for ids in encoded]
        source = torch.full((len(encoded), max(map(len, encoded))), self.tokenizer.pad_id,
                            dtype=torch.long, device=self.device)
        for index, ids in enumerate(encoded):
            source[index, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=self.device)
        outputs = greedy_decode_batch(self.model, source, self.tokenizer.bos_id,
                                      self.tokenizer.eos_id, self.tokenizer.pad_id,
                                      max_generation_length)
        return [self.tokenizer.decode(ids) for ids in outputs]
