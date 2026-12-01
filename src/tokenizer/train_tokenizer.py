"""仅用训练集拟合中英共享 SentencePiece BPE 词表。"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Union

import sentencepiece as sentencepiece


def train_shared_tokenizer(train_jsonl: Union[str, Path], output_dir: Union[str, Path],
                           vocab_size: int = 8000) -> dict:
    train_jsonl = Path(train_jsonl)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = output_dir / "shared_spm_{}".format(vocab_size)
    model_path = Path(str(prefix) + ".model")
    vocab_path = Path(str(prefix) + ".vocab")
    if model_path.exists() or vocab_path.exists():
        raise FileExistsError("词表输出已存在，拒绝覆盖: {}".format(prefix))

    pair_count = 0
    work_dir = Path(__file__).resolve().parents[2] / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="translation_spm_", dir=str(work_dir)) as temp:
        en_path = Path(temp) / "train.en.txt"
        zh_path = Path(temp) / "train.zh.txt"
        with train_jsonl.open("r", encoding="utf-8") as source, \
                en_path.open("w", encoding="utf-8", newline="\n") as en_out, \
                zh_path.open("w", encoding="utf-8", newline="\n") as zh_out:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row.get("en"), str) or not isinstance(row.get("zh"), str):
                    raise ValueError("训练集第 {} 行缺少字符串 en/zh".format(line_number))
                en_out.write(row["en"].replace("\n", " ") + "\n")
                zh_out.write(row["zh"].replace("\n", " ") + "\n")
                pair_count += 1
        if pair_count == 0:
            raise ValueError("训练集为空，无法训练词表")
        sentencepiece.SentencePieceTrainer.train(
            input=[str(en_path), str(zh_path)], model_prefix=str(prefix),
            model_type="bpe", vocab_size=vocab_size,
            pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            character_coverage=0.9995, hard_vocab_limit=False,
            shuffle_input_sentence=False, normalization_rule_name="identity",
            minloglevel=2,
        )

    from src.tokenizer.tokenizer import SharedTokenizer
    tokenizer = SharedTokenizer(model_path)
    metadata = {
        "model_file": model_path.name,
        "vocab_file": vocab_path.name,
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": tokenizer.vocab_size,
        "training_pairs": pair_count,
        "special_tokens": {"pad_id": tokenizer.pad_id, "unk_id": tokenizer.unk_id,
                           "bos_id": tokenizer.bos_id, "eos_id": tokenizer.eos_id},
        "training_source": str(train_jsonl),
    }
    (output_dir / "shared_tokenizer_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metadata
