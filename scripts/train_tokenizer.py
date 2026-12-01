"""训练共享 SentencePiece 词表。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tokenizer.train_tokenizer import train_shared_tokenizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=str(ROOT / "data/train/train.jsonl"))
    parser.add_argument("--output-dir", default=str(ROOT / "models/tokenizer"))
    parser.add_argument("--vocab-size", type=int, default=8000)
    args = parser.parse_args()
    result = train_shared_tokenizer(args.train, args.output_dir, args.vocab_size)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
