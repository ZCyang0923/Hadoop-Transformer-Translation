"""按完整句对和固定随机种子划分数据集。"""

from __future__ import annotations

import random
from typing import Dict, Iterable, Tuple


def split_records(records: Iterable[dict], train_ratio: float = 0.8,
                  validation_ratio: float = 0.1, test_ratio: float = 0.1,
                  seed: int = 42) -> Tuple[list[dict], list[dict], list[dict]]:
    total = train_ratio + validation_ratio + test_ratio
    if any(r < 0 for r in (train_ratio, validation_ratio, test_ratio)) or abs(total - 1.0) > 1e-8:
        raise ValueError("train/validation/test 比例必须非负且总和为 1")
    rows = list(records)
    random.Random(seed).shuffle(rows)
    n_train = int(len(rows) * train_ratio)
    n_validation = int(len(rows) * validation_ratio)
    return (rows[:n_train], rows[n_train:n_train + n_validation],
            rows[n_train + n_validation:])
