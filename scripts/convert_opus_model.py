"""将本地 Marian NPZ 转为 CTranslate2 格式，不下载或覆盖模型。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ctranslate2

from src.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--quantization", choices=("float32", "float16", "int8", "int8_float32",
                                                   "int8_float16", "int16"), default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    local = config.get("local", {})
    settings = config.get("opus_mt", {})
    source = Path(local.get("opus_model_path", ""))
    destination = Path(local.get("opus_converted_path", ""))
    if not source.is_dir():
        raise FileNotFoundError("Marian 模型目录不存在：{}".format(source))
    if destination.exists():
        raise FileExistsError("拒绝覆盖已有转换目录：{}".format(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    quantization = args.quantization or settings.get("conversion_quantization", "float16")
    converter = ctranslate2.converters.OpusMTConverter(str(source))
    converter.convert(str(destination), quantization=quantization)
    print("转换完成：{} (quantization={})".format(destination, quantization))


if __name__ == "__main__":
    main()
