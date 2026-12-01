"""读取常见中英平行语料，并统一为 id/en/zh 记录。"""

from __future__ import annotations

import json
from pathlib import Path
from itertools import zip_longest
from typing import Dict, Iterator, Optional, Union

Record = Dict[str, object]
PathLike = Union[str, Path]


def iter_tsv(path: PathLike, encoding: str = "utf-8") -> Iterator[Record]:
    """读取 TSV；取前两列作为英文和中文，额外列（如 Tatoeba 授权信息）忽略。"""
    with Path(path).open("r", encoding=_encoding_sig(encoding), newline=None) as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            fields = line.split("\t")
            if len(fields) < 2:
                raise ValueError("TSV 第 {} 行少于两列".format(line_number))
            yield {"id": line_number, "en": fields[0], "zh": fields[1]}


def iter_jsonl(path: PathLike, encoding: str = "utf-8") -> Iterator[Record]:
    """读取 JSONL，要求每行是包含 en 和 zh 字段的对象。"""
    with Path(path).open("r", encoding=_encoding_sig(encoding), newline=None) as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError("JSONL 第 {} 行格式错误: {}".format(line_number, exc)) from exc
            if not isinstance(value, dict) or "en" not in value or "zh" not in value:
                raise ValueError("JSONL 第 {} 行必须是含 en/zh 的对象".format(line_number))
            yield {"id": value.get("id", line_number), "en": value["en"], "zh": value["zh"]}


def _encoding_sig(encoding: str) -> str:
    """UTF-8 输入同时兼容可选 BOM。"""
    return "utf-8-sig" if encoding.lower().replace("_", "-") == "utf-8" else encoding


def iter_records(path: PathLike, file_format: str = "auto", encoding: str = "utf-8") -> Iterator[Record]:
    """按显式格式或扩展名读取 TSV/JSONL。"""
    fmt = file_format.lower()
    if fmt == "auto":
        suffix = Path(path).suffix.lower()
        fmt = "jsonl" if suffix in (".jsonl", ".ndjson") else "tsv"
    if fmt == "tsv":
        return iter_tsv(path, encoding)
    if fmt in ("jsonl", "ndjson"):
        return iter_jsonl(path, encoding)
    raise ValueError("不支持的语料格式: {}（支持 tsv/jsonl）".format(file_format))


def iter_parallel_text(en_path: PathLike, zh_path: PathLike,
                       encoding: str = "utf-8") -> Iterator[Record]:
    """逐行读取双文件平行语料；任一侧提前结束时立即报错，避免静默错配。"""
    with Path(en_path).open("r", encoding=_encoding_sig(encoding), newline=None) as en_stream, \
            Path(zh_path).open("r", encoding=_encoding_sig(encoding), newline=None) as zh_stream:
        for line_number, pair in enumerate(zip_longest(en_stream, zh_stream), start=1):
            en, zh = pair
            if en is None or zh is None:
                raise ValueError("平行文件行数不一致，差异出现在第 {} 行附近".format(line_number))
            yield {"id": line_number, "en": en, "zh": zh}


def load_records(path: PathLike, file_format: str = "auto", encoding: str = "utf-8",
                 limit: Optional[int] = None) -> list[Record]:
    """读取记录到内存；limit 可限制读取数量，适合小样本准备。"""
    rows = []
    for row in iter_records(path, file_format, encoding):
        rows.append(row)
        if limit is not None and len(rows) >= limit:
            break
    return rows
