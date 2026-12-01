"""测试集推理与 SacreBLEU 评估，不参与梯度更新。"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sacrebleu

from src.inference.translator import Translator


def evaluate(checkpoint, tokenizer, test_file, direction, output_dir,
             batch_size=16, limit=0, device="auto", max_generation_length=128):
    rows = []
    with Path(test_file).open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    if not rows:
        raise ValueError("测试集为空")
    source_key, reference_key = (("en", "zh") if direction == "en-zh" else ("zh", "en"))
    translator = Translator(checkpoint, tokenizer, direction, device=device)
    references = [row[reference_key] for row in rows]
    bleu_tokenizer = "zh" if direction == "en-zh" else "13a"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    details_path = output_dir / (direction.replace("-", "_") + "_predictions.jsonl")
    cached = []
    if details_path.exists():
        cached = [json.loads(line) for line in details_path.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    cache_matches = len(cached) == len(rows) and all(
        int(saved["id"]) == int(row["id"]) and saved["source"] == row[source_key]
        and saved["reference"] == row[reference_key]
        for saved, row in zip(cached, rows))
    if cache_matches:
        predictions = [saved["prediction"] for saved in cached]
        elapsed = None
        predictions_reused = True
    else:
        predictions = []
        started = time.perf_counter()
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            predictions.extend(translator.translate_batch(
                [row[source_key] for row in batch], max_generation_length=max_generation_length))
        elapsed = time.perf_counter() - started
        predictions_reused = False
        with details_path.open("w", encoding="utf-8", newline="\n") as stream:
            for row, prediction in zip(rows, predictions):
                stream.write(json.dumps({"id": row["id"], "source": row[source_key],
                                         "reference": row[reference_key],
                                         "prediction": prediction}, ensure_ascii=False) + "\n")
    # 中译英按英文默认 13a；英译中使用 SacreBLEU 的中文分词器。
    metric = sacrebleu.metrics.BLEU(tokenize=bleu_tokenizer)
    bleu = metric.corpus_score(predictions, [references])
    result = {"direction": direction, "checkpoint": str(checkpoint),
              "test_pairs": len(rows), "bleu": bleu.score,
              "tokenizer": bleu_tokenizer,
              "max_generation_length": max_generation_length,
              "bleu_signature": str(metric.get_signature()),
              "prediction_seconds": round(elapsed, 2) if elapsed is not None else None,
              "predictions_reused": predictions_reused,
              "predictions_file": str(details_path),
              "examples": [{"source": rows[i][source_key],
                            "reference": references[i], "prediction": predictions[i]}
                           for i in range(min(5, len(rows)))]}
    result_path = output_dir / (direction.replace("-", "_") + "_bleu.json")
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=("en-zh", "zh-en"), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", default="models/tokenizer/shared_spm_8000.model")
    parser.add_argument("--test", default="data/test/test.jsonl")
    parser.add_argument("--output-dir", default="models/evaluations")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-generation-length", type=int, default=128)
    args = parser.parse_args()
    result = evaluate(args.checkpoint, args.tokenizer, args.test, args.direction,
                      args.output_dir, args.batch_size, args.limit, args.device,
                      args.max_generation_length)
    # Windows 控制台默认代码页可能无法输出 CJK/UNK 字符，转义显示不影响 UTF-8 结果文件。
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
