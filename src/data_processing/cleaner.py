"""平行句对清洗、去重和基础长度统计。"""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Dict, Iterable, Iterator, Optional, Tuple

Record = Dict[str, object]
MOJIBAKE_MARKERS = ("\ufffd", "锟斤拷", "ï¿½", "Ã", "Â", "â€", "ðŸ")


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _has_garbage(text: str) -> bool:
    if any(marker in text for marker in MOJIBAKE_MARKERS):
        return True
    return any((ord(char) < 32 and char not in "\t\n\r") or 0x7F <= ord(char) <= 0x9F for char in text)


def _english_words(text: str) -> int:
    return len(re.findall(r"\b[\w]+(?:['’][\w]+)?\b", text, flags=re.UNICODE))


def clean_records(records: Iterable[Record], max_en_chars: int = 500,
                  max_zh_chars: int = 300, max_samples: Optional[int] = None,
                  sample: bool = False, seed: int = 42) -> Tuple[list[Record], dict]:
    """清洗句对；sample=True 时用蓄水池抽样，保证大输入流也不必全部驻留内存。"""
    counts = Counter()
    seen = set()
    kept = []
    rng = random.Random(seed)
    eligible = 0
    for row in records:
        counts["before"] += 1
        en, zh = _text(row.get("en")), _text(row.get("zh"))
        if not en or not zh:
            counts["empty"] += 1
            continue
        if _has_garbage(en) or _has_garbage(zh):
            counts["garbled"] += 1
            continue
        if len(en) > max_en_chars or len(zh) > max_zh_chars:
            counts["too_long"] += 1
            continue
        key = (en, zh)
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        eligible += 1
        normalized = {"id": eligible, "en": en, "zh": zh}
        if max_samples is None:
            kept.append(normalized)
        elif sample:
            if len(kept) < max_samples:
                kept.append(normalized)
            else:
                index = rng.randrange(eligible)
                if index < max_samples:
                    kept[index] = normalized
        elif len(kept) < max_samples:
            kept.append(normalized)
    counts["eligible"] = eligible
    counts["after"] = len(kept)
    counts["sampled_out"] = max(0, eligible - len(kept))
    en_chars = [len(row["en"]) for row in kept]
    zh_chars = [len(row["zh"]) for row in kept]
    en_words = [_english_words(row["en"]) for row in kept]
    counts["lengths"] = {
        "en_char_avg": round(sum(en_chars) / len(en_chars), 2) if en_chars else 0,
        "zh_char_avg": round(sum(zh_chars) / len(zh_chars), 2) if zh_chars else 0,
        "en_word_avg": round(sum(en_words) / len(en_words), 2) if en_words else 0,
        "en_char_max": max(en_chars, default=0),
        "zh_char_max": max(zh_chars, default=0),
    }
    return kept, dict(counts)
