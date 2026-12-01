import json

import pytest

from src.data_processing.cleaner import clean_records
from src.data_processing.loader import iter_jsonl, iter_parallel_text, iter_tsv
from src.data_processing.splitter import split_records


def test_tsv_reads_first_two_columns_and_bom(tmp_path):
    path = tmp_path / "pairs.tsv"
    path.write_text("\ufeffHello!\t你好！\tlicense\n", encoding="utf-8")
    rows = list(iter_tsv(path))
    assert rows == [{"id": 1, "en": "Hello!", "zh": "你好！"}]


def test_jsonl_reads_pair_and_reports_bad_line(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text('{"id":7,"en":"Hello?","zh":"你好？"}\n', encoding="utf-8")
    assert list(iter_jsonl(path))[0]["id"] == 7
    path.write_text('{bad}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="第 1 行"):
        list(iter_jsonl(path))


def test_parallel_text_fails_on_unequal_line_counts(tmp_path):
    en, zh = tmp_path / "en", tmp_path / "zh"
    en.write_text("one\ntwo\n", encoding="utf-8")
    zh.write_text("一\n", encoding="utf-8")
    with pytest.raises(ValueError, match="行数不一致"):
        list(iter_parallel_text(en, zh))


def test_cleaner_preserves_punctuation_and_filters_bad_rows():
    rows = [
        {"en": "Hello, world!", "zh": "你好，世界！"},
        {"en": "Hello, world!", "zh": "你好，世界！"},
        {"en": " ", "zh": "内容"},
        {"en": "bad\ufffdtext", "zh": "乱码"},
        {"en": "ok", "zh": ""},
        {"en": "x" * 21, "zh": "很长", "id": 6},
    ]
    cleaned, stats = clean_records(rows, max_en_chars=20)
    assert cleaned == [{"id": 1, "en": "Hello, world!", "zh": "你好，世界！"}]
    assert stats["before"] == 6
    assert stats["duplicate"] == 1
    assert stats["empty"] == 2
    assert stats["garbled"] == 1
    assert stats["too_long"] == 1


def test_split_is_deterministic_and_keeps_pair_records():
    records = [{"id": i, "en": "en{}".format(i), "zh": "zh{}".format(i)} for i in range(100)]
    a = split_records(records, seed=17)
    b = split_records(records, seed=17)
    assert a == b
    assert tuple(map(len, a)) == (80, 10, 10)
    assert {r["id"] for part in a for r in part} == set(range(100))
