"""在独立测试集上评估本地 OPUS-MT 中文到英文模型。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import sacrebleu

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.opus_mt import OpusMTTranslator


def project_path(path):
    """相对路径始终以项目根目录为基准，避免依赖 IDE 当前工作目录。"""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def evaluate(test_file, output_dir="models/evaluations", limit=0, batch_size=16,
             config_path=None, device=None):
    test_file = project_path(test_file)
    output_dir = project_path(output_dir)
    if config_path is not None:
        config_path = project_path(config_path)
    rows = []
    with Path(test_file).open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("zh", "").strip() or not row.get("en", "").strip():
                continue
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise ValueError("测试集没有有效中英句对")

    translator = OpusMTTranslator(config_path=config_path, device=device)
    load_before_inference = translator.load_seconds
    started = time.perf_counter()
    predictions = []
    for offset in range(0, len(rows), batch_size):
        predictions.extend(translator.translate_batch(
            [row["zh"] for row in rows[offset:offset + batch_size]]))
    elapsed = time.perf_counter() - started
    deferred_load_seconds = max(0.0, translator.load_seconds - load_before_inference)
    inference_seconds = max(0.0, elapsed - deferred_load_seconds)
    references = [row["en"] for row in rows]
    metric = sacrebleu.metrics.BLEU(tokenize="13a")
    score = metric.corpus_score(predictions, [references])

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    details_path = out / "opus_mt_zh_en_predictions.jsonl"
    with details_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, (row, prediction) in enumerate(zip(rows, predictions)):
            record = {"id": row.get("id", index + 1), "source_zh": row["zh"],
                      "prediction_en": prediction, "reference_en": row["en"]}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    result = {
        "model_kind": "pretrained_opus_mt_marian",
        "direction": "zh-en",
        "test_samples": len(rows),
        "bleu": score.score,
        "bleu_signature": str(metric.get_signature()),
        "model_load_seconds": round(translator.load_seconds, 4),
        "inference_seconds": round(inference_seconds, 4),
        "average_sentence_seconds": inference_seconds / len(rows),
        "device": translator.device,
        "compute_type": translator.compute_type,
        "predictions_file": str(details_path),
        "examples": [{"source_zh": rows[i]["zh"], "prediction_en": predictions[i],
                      "reference_en": rows[i]["en"]}
                     for i in range(min(5, len(rows)))]}
    result_path = out / "opus_mt_zh_en_bleu.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, default=PROJECT_ROOT / "data/test/test.jsonl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models/evaluations")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    args = parser.parse_args()
    result = evaluate(args.test, args.output_dir, args.limit, args.batch_size,
                      args.config, args.device)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
