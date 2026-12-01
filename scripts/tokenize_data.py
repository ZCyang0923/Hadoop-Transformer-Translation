"""使用共享词表编码 train/validation/test 句对。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tokenizer.tokenizer import SharedTokenizer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "models/tokenizer/shared_spm_8000.model"))
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    args = parser.parse_args()
    tokenizer = SharedTokenizer(args.model)
    base = Path(args.data_dir)
    for split in ("train", "validation", "test"):
        source = base / split / (split + ".jsonl")
        target = base / "tokenized" / (split + ".jsonl")
        if target.exists():
            raise FileExistsError("拒绝覆盖已有 tokenized 数据: {}".format(target))
        target.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with source.open("r", encoding="utf-8") as src, target.open("w", encoding="utf-8", newline="\n") as dst:
            for line in src:
                if not line.strip():
                    continue
                row = json.loads(line)
                result = {"id": row["id"], "en_ids": tokenizer.encode(row["en"], True),
                          "zh_ids": tokenizer.encode(row["zh"], True)}
                dst.write(json.dumps(result) + "\n")
                count += 1
        print("{}: {} pairs -> {}".format(split, count, target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
