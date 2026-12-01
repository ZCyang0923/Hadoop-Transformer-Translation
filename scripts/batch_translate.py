"""批量翻译 JSONL，可直接从 HDFS 下载输入并安全上传翻译结果。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hadoop.hdfs_manager import HDFSManager
from src.inference.opus_mt import OpusMTTranslator
from src.utils.config import load_config


def batch_translate(input_path, output_path, config_path=None, batch_size=16,
                    hdfs_output=None, device=None):
    config = load_config(config_path)
    manager = HDFSManager(uri=config.get("hadoop", {}).get("hdfs_uri", "hdfs://ns1"))
    input_name = str(input_path)
    temp_context = None
    if input_name.startswith("hdfs://"):
        temp_context = tempfile.TemporaryDirectory(prefix="opus_hdfs_input_", dir=ROOT / "work")
        local_input = Path(temp_context.name) / "input.jsonl"
        manager.download_new(input_name, local_input)
    else:
        local_input = Path(input_name)
    if not local_input.is_file():
        raise FileNotFoundError(str(local_input))

    output = Path(output_path)
    if output.exists():
        raise FileExistsError("拒绝覆盖本地结果文件：{}".format(output))
    stats_path = output.with_suffix(output.suffix + ".stats.json")
    if stats_path.exists():
        raise FileExistsError("拒绝覆盖统计文件：{}".format(stats_path))
    output.parent.mkdir(parents=True, exist_ok=True)

    translator = OpusMTTranslator(config_path=config_path, device=device)
    load_before_inference = translator.load_seconds
    total = 0
    started = time.perf_counter()
    try:
        with local_input.open("r", encoding="utf-8") as source, \
                output.open("x", encoding="utf-8", newline="\n") as target:
            while True:
                rows = []
                for _ in range(batch_size):
                    line = source.readline()
                    if not line:
                        break
                    if line.strip():
                        row = json.loads(line)
                        if not isinstance(row.get("zh"), str) or not row["zh"].strip():
                            raise ValueError("输入句对缺少非空 zh 字段 (id={})".format(row.get("id")))
                        rows.append(row)
                if not rows:
                    break
                predictions = translator.translate_batch([row["zh"] for row in rows])
                for row, prediction in zip(rows, predictions):
                    record = {"id": row.get("id", total + 1), "zh": row["zh"],
                              "en": prediction, "model": "pretrained_opus_mt_marian"}
                    target.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total += 1
        elapsed = time.perf_counter() - started
        deferred_load_seconds = max(0.0, translator.load_seconds - load_before_inference)
        inference_seconds = max(0.0, elapsed - deferred_load_seconds)
        stats = {"model_kind": "pretrained_opus_mt_marian", "direction": "zh-en",
                 "input": input_name, "output": str(output), "translated_pairs": total,
                 "model_load_seconds": round(translator.load_seconds, 4),
                 "inference_seconds": round(inference_seconds, 4),
                 "average_sentence_seconds": inference_seconds / max(total, 1),
                 "device": translator.device, "compute_type": translator.compute_type}
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
        if hdfs_output:
            manager.upload_new(output, hdfs_output)
            manager.upload_new(stats_path, hdfs_output + ".stats.json")
        return stats
    finally:
        if temp_context is not None:
            temp_context.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="本地 JSONL 或 hdfs://.../file.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="新建的本地结果 JSONL")
    parser.add_argument("--hdfs-output", help="可选 HDFS 结果路径；必须尚不存在")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    args = parser.parse_args()
    result = batch_translate(args.input, args.output, args.config, args.batch_size,
                             args.hdfs_output, args.device)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
