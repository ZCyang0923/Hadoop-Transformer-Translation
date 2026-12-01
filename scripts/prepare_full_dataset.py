"""流式清洗全量双文件语料、SQLite 精确去重并按句对划分，避免将千万句对装入内存。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sqlite3
import sys
import tempfile
import time
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processing.cleaner import _has_garbage


def english_words(text):
    return len(re.findall(r"\b[\w]+(?:['’][\w]+)?\b", text, flags=re.UNICODE))


def write_jsonl(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare(en_path, zh_path, output_dir, seed=42, max_en_chars=500,
            max_zh_chars=300, batch_rows=5000):
    output_dir = Path(output_dir)
    targets = [output_dir / "processed/parallel_corpus.jsonl",
               output_dir / "processed/cleaning_stats.json",
               output_dir / "processed/hive/parallel_corpus.tsv",
               output_dir / "train/train.jsonl",
               output_dir / "validation/validation.jsonl",
               output_dir / "test/test.jsonl"]
    existing = [str(path) for path in targets if path.exists()]
    if existing:
        raise FileExistsError("full-scale 输出已存在，拒绝覆盖：{}".format(", ".join(existing)))
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)

    work = ROOT / "work"
    work.mkdir(parents=True, exist_ok=True)
    db_fd, db_name = tempfile.mkstemp(prefix="full_scale_dedup_", suffix=".sqlite3", dir=str(work))
    os.close(db_fd)
    db_path = Path(db_name)
    db_path.unlink()
    connection = sqlite3.connect(str(db_path))
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute("PRAGMA temp_store=FILE")
    connection.execute("PRAGMA cache_size=-262144")
    connection.execute("CREATE TABLE pairs (source_id INTEGER PRIMARY KEY, en TEXT NOT NULL, zh TEXT NOT NULL, UNIQUE(en, zh))")

    stats = {"before": 0, "empty": 0, "garbled": 0, "too_long": 0,
             "duplicate": 0, "after": 0}
    batch = []
    started = time.perf_counter()
    with Path(en_path).open("r", encoding="utf-8", newline=None) as en_stream, \
            Path(zh_path).open("r", encoding="utf-8", newline=None) as zh_stream:
        for source_id, pair in enumerate(zip_longest(en_stream, zh_stream), start=1):
            en, zh = pair
            if en is None or zh is None:
                raise ValueError("英中行数不一致，第 {} 行后提前结束".format(source_id))
            stats["before"] += 1
            en, zh = en.strip(), zh.strip()
            if not en or not zh:
                stats["empty"] += 1
                continue
            if _has_garbage(en) or _has_garbage(zh):
                stats["garbled"] += 1
                continue
            if len(en) > max_en_chars or len(zh) > max_zh_chars:
                stats["too_long"] += 1
                continue
            batch.append((source_id, en, zh))
            if len(batch) >= batch_rows:
                before_changes = connection.total_changes
                connection.executemany("INSERT OR IGNORE INTO pairs VALUES (?, ?, ?)", batch)
                stats["duplicate"] += len(batch) - (connection.total_changes - before_changes)
                connection.commit()
                batch.clear()
                if stats["before"] % 500000 == 0:
                    logging.info("scanned=%d elapsed=%.1fs", stats["before"], time.perf_counter()-started)
    if batch:
        before_changes = connection.total_changes
        connection.executemany("INSERT OR IGNORE INTO pairs VALUES (?, ?, ?)", batch)
        stats["duplicate"] += len(batch) - (connection.total_changes - before_changes)
        connection.commit()
    stats["after"] = connection.execute("SELECT COUNT(*) FROM pairs").fetchone()[0]

    rng = random.Random(seed)
    split_counts = {"train": 0, "validation": 0, "test": 0}
    totals = {"en_chars": 0, "zh_chars": 0, "en_words": 0}
    maxima = {"en_chars": 0, "zh_chars": 0}
    processed_path, train_path, validation_path, test_path = targets[0], targets[3], targets[4], targets[5]
    with processed_path.open("w", encoding="utf-8", newline="\n") as processed, \
            (output_dir / "processed/hive/parallel_corpus.tsv").open("w", encoding="utf-8", newline="\n") as hive, \
            train_path.open("w", encoding="utf-8", newline="\n") as train, \
            validation_path.open("w", encoding="utf-8", newline="\n") as validation, \
            test_path.open("w", encoding="utf-8", newline="\n") as test:
        outputs = [train] * 8 + [validation, test]
        for index, (source_id, en, zh) in enumerate(connection.execute(
                "SELECT source_id, en, zh FROM pairs ORDER BY source_id"), start=1):
            row = {"id": source_id, "en": en, "zh": zh}
            write_jsonl(processed, row)
            hive.write("{}\x01{}\x01{}\n".format(source_id, en, zh))
            split = rng.randrange(10)
            outputs[split].write(json.dumps(row, ensure_ascii=False) + "\n")
            name = "train" if split < 8 else ("validation" if split == 8 else "test")
            split_counts[name] += 1
            totals["en_chars"] += len(en)
            totals["zh_chars"] += len(zh)
            totals["en_words"] += english_words(en)
            maxima["en_chars"] = max(maxima["en_chars"], len(en))
            maxima["zh_chars"] = max(maxima["zh_chars"], len(zh))
            if index % 500000 == 0:
                logging.info("writing=%d/%d", index, stats["after"])

    stats["split_counts"] = split_counts
    stats["seed"] = seed
    stats["source"] = {"en": str(en_path), "zh": str(zh_path)}
    stats["lengths"] = {
        "en_char_avg": round(totals["en_chars"] / max(stats["after"], 1), 2),
        "zh_char_avg": round(totals["zh_chars"] / max(stats["after"], 1), 2),
        "en_word_avg": round(totals["en_words"] / max(stats["after"], 1), 2),
        "en_char_max": maxima["en_chars"], "zh_char_max": maxima["zh_chars"],
    }
    stats["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    (output_dir / "processed/cleaning_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    connection.close()
    db_path.unlink()
    logging.info("complete: %s", json.dumps(stats, ensure_ascii=True))
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--en", required=True)
    parser.add_argument("--zh", required=True)
    parser.add_argument("--output-dir", default=str(ROOT / "data/full_scale"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-en-chars", type=int, default=500)
    parser.add_argument("--max-zh-chars", type=int, default=300)
    args = parser.parse_args()
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            log_dir / "full_scale_data_preparation.log", encoding="utf-8")])
    prepare(args.en, args.zh, args.output_dir, args.seed, args.max_en_chars, args.max_zh_chars)


if __name__ == "__main__":
    main()
