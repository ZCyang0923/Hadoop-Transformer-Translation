"""第一阶段数据准备入口：读取、清洗、统计并按句对划分。"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import islice
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing.cleaner import clean_records
from src.data_processing.loader import iter_parallel_text, iter_records
from src.data_processing.splitter import split_records


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_hive_tsv(path: Path, rows: list[dict]) -> None:
    """写 Hive 的控制字符分隔文本；清洗器已过滤字段内控制字符。"""
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write("{}\x01{}\x01{}\n".format(row["id"], row["en"], row["zh"]))


def main() -> int:
    parser = argparse.ArgumentParser(description="准备中英平行语料的清洗样本与数据集划分")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="TSV 或 JSONL 文件")
    source.add_argument("--en", help="双文件语料的英文文件")
    parser.add_argument("--zh", help="双文件语料的中文文件（与 --en 配套）")
    parser.add_argument("--format", choices=("auto", "tsv", "jsonl"), default="auto")
    parser.add_argument("--source-limit", type=int, default=10000,
                        help="最多读取源文件前 N 条用于首轮验证；0 表示读完整文件")
    parser.add_argument("--max-samples", type=int, default=10000,
                        help="清洗后保留数量上限；0 表示不限制")
    parser.add_argument("--sample", action="store_true", help="从读取到的合格句对中固定种子抽样")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "data"))
    args = parser.parse_args()

    if bool(args.en) != bool(args.zh):
        parser.error("--en 和 --zh 必须同时提供")
    if args.source_limit < 0 or args.max_samples < 0:
        parser.error("限制参数不能为负数")

    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(log_dir / "data_preparation.log", encoding="utf-8")])

    records = (iter_parallel_text(args.en, args.zh) if args.en else
               iter_records(args.input, args.format))
    if args.source_limit:
        records = islice(records, args.source_limit)
    cleaned, stats = clean_records(
        records, max_samples=args.max_samples or None, sample=args.sample, seed=args.seed)
    if not cleaned:
        logging.error("清洗后没有可用句对；请检查输入格式、编码和过滤阈值。")
        return 2

    train, validation, test = split_records(cleaned, seed=args.seed)
    output_root = Path(args.output_dir)
    destinations = {
        output_root / "processed" / "parallel_corpus.jsonl": cleaned,
        output_root / "train" / "train.jsonl": train,
        output_root / "validation" / "validation.jsonl": validation,
        output_root / "test" / "test.jsonl": test,
    }
    stats_path = output_root / "processed" / "cleaning_stats.json"
    hive_path = output_root / "processed" / "hive" / "parallel_corpus.tsv"
    all_paths = [*destinations, stats_path, hive_path]
    existing = [str(p) for p in all_paths if p.exists()]
    if existing:
        logging.error("为避免覆盖已有数据，以下输出已存在：%s", ", ".join(existing))
        return 3
    for path, rows in destinations.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_jsonl(path, rows)
    hive_path.parent.mkdir(parents=True, exist_ok=True)
    _write_hive_tsv(hive_path, cleaned)
    stats.update({"source": args.input if args.input else {"en": args.en, "zh": args.zh},
                  "source_limit": args.source_limit or None, "sampled": args.sample,
                  "seed": args.seed, "split_counts": {"train": len(train),
                  "validation": len(validation), "test": len(test)}})
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logging.info("读取 %s 条，清洗保留 %s 条；划分 train=%s validation=%s test=%s",
                 stats["before"], len(cleaned), len(train), len(validation), len(test))
    logging.info("长度统计：%s", stats["lengths"])
    logging.info("输出统计：%s", stats_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
