"""翻译评估指标。"""

import sacrebleu


def corpus_bleu(predictions, references, direction):
    if direction not in ("en-zh", "zh-en"):
        raise ValueError("direction 必须是 en-zh 或 zh-en")
    tokenizer = "zh" if direction == "en-zh" else "13a"
    metric = sacrebleu.metrics.BLEU(tokenize=tokenizer)
    score = metric.corpus_score(predictions, [references])
    return {"score": score.score, "signature": str(metric.get_signature()),
            "tokenizer": tokenizer}
