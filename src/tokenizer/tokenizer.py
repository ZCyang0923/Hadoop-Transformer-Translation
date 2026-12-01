"""SentencePiece 双语共享词表的轻量封装。"""

from __future__ import annotations

from pathlib import Path
from typing import List, Union

import sentencepiece as sentencepiece


class SharedTokenizer:
    def __init__(self, model_path: Union[str, Path]):
        self.model_path = str(model_path)
        self.processor = sentencepiece.SentencePieceProcessor(model_file=self.model_path)
        self.pad_id = self.processor.pad_id()
        self.unk_id = self.processor.unk_id()
        self.bos_id = self.processor.bos_id()
        self.eos_id = self.processor.eos_id()

    @property
    def vocab_size(self) -> int:
        return self.processor.get_piece_size()

    def encode(self, text: str, add_bos_eos: bool = False) -> List[int]:
        ids = self.processor.encode(text, out_type=int)
        if add_bos_eos:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            ids = [int(i) for i in ids if int(i) not in
                   (self.pad_id, self.bos_id, self.eos_id)]
        return self.processor.decode(ids)
