"""调用本地 OPUS-MT 模型进行中文到英文翻译。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.opus_mt import OpusMTTranslator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="要翻译的中文")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    args = parser.parse_args()
    translator = OpusMTTranslator(device=args.device)
    print(translator.translate(args.text))
    print("device={} compute={} load_seconds={:.3f}".format(
        translator.device, translator.compute_type, translator.load_seconds), file=sys.stderr)


if __name__ == "__main__":
    main()
