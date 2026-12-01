"""已分词平行句对数据集和右侧 Padding 批处理。"""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, IterableDataset


class ParallelTokenDataset(Dataset):
    def __init__(self, path, direction: str):
        if direction not in ("en-zh", "zh-en"):
            raise ValueError("direction 必须是 en-zh 或 zh-en")
        self.rows = []
        self.direction = direction
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                src_key, tgt_key = (("en_ids", "zh_ids") if direction == "en-zh"
                                    else ("zh_ids", "en_ids"))
                self.rows.append((int(row["id"]), row[src_key], row[tgt_key]))
        if not self.rows:
            raise ValueError("tokenized dataset is empty: {}".format(path))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class StreamingParallelTokenDataset(IterableDataset):
    """超大 JSONL 的有界内存数据集；使用缓冲区打乱，不将千万句对装入内存。"""
    def __init__(self, path, direction: str, shuffle_buffer: int = 10000, seed: int = 42):
        if direction not in ("en-zh", "zh-en"):
            raise ValueError("direction 必须是 en-zh 或 zh-en")
        self.path = Path(path)
        self.direction = direction
        self.shuffle_buffer = max(1, shuffle_buffer)
        self.seed = seed
        self.epoch = 0
        with self.path.open("r", encoding="utf-8") as stream:
            self.count = sum(1 for line in stream if line.strip())
        if self.count == 0:
            raise ValueError("tokenized dataset is empty: {}".format(path))

    def __len__(self):
        return self.count

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        src_key, tgt_key = (("en_ids", "zh_ids") if self.direction == "en-zh"
                            else ("zh_ids", "en_ids"))
        buffer = []
        with self.path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                item = (int(row["id"]), row[src_key], row[tgt_key])
                if len(buffer) < self.shuffle_buffer:
                    buffer.append(item)
                else:
                    index = rng.randrange(len(buffer))
                    yield buffer[index]
                    buffer[index] = item
        rng.shuffle(buffer)
        yield from buffer


def collate_parallel(batch, pad_id: int = 0, max_length: int = None, eos_id: int = 3):
    """把 source 和 target 分开右侧补 PAD；不改变任何句对配对关系。"""
    ids, sources, targets = zip(*batch)
    if max_length is not None:
        def truncate(values):
            if len(values) <= max_length:
                return values
            clipped = list(values[:max_length])
            clipped[-1] = eos_id
            return clipped
        sources = tuple(truncate(x) for x in sources)
        targets = tuple(truncate(x) for x in targets)
    max_src, max_tgt = max(map(len, sources)), max(map(len, targets))
    src = torch.full((len(batch), max_src), pad_id, dtype=torch.long)
    tgt = torch.full((len(batch), max_tgt), pad_id, dtype=torch.long)
    for index, values in enumerate(sources):
        src[index, :len(values)] = torch.tensor(values, dtype=torch.long)
    for index, values in enumerate(targets):
        tgt[index, :len(values)] = torch.tensor(values, dtype=torch.long)
    return torch.tensor(ids), src, tgt
