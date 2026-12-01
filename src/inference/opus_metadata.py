"""只读提取 Marian NPZ 自带的架构元数据和权重形状。"""

from __future__ import annotations

import io
from pathlib import Path
import zipfile

import numpy as np
import yaml


def read_opus_metadata(model_dir):
    model_dir = Path(model_dir)
    archives = list(model_dir.glob("*.npz"))
    if len(archives) != 1:
        raise FileNotFoundError("期望模型目录恰有一个 Marian .npz 权重文件")
    weights = archives[0]
    with zipfile.ZipFile(weights) as archive:
        raw = np.load(io.BytesIO(archive.read("special:model.yml.npy")), allow_pickle=False)
        config = yaml.safe_load(raw.tobytes().decode("utf-8", "replace").rstrip("\x00"))
        parameter_count = 0
        for member in archive.infolist():
            if not member.filename.endswith(".npy") or member.filename == "special:model.yml.npy":
                continue
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, _ = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, _ = np.lib.format.read_array_header_2_0(stream)
                else:
                    shape, _, _ = np.lib.format._read_array_header(stream, version)
            if shape:
                count = 1
                for size in shape:
                    count *= size
                parameter_count += count
    config["parameter_count"] = parameter_count
    config["weight_file"] = weights.name
    config["weight_bytes"] = weights.stat().st_size
    config["encoder_layers"] = config.get("enc-depth")
    config["decoder_layers"] = config.get("dec-depth")
    config["attention_heads"] = config.get("transformer-heads")
    config["d_model"] = config.get("dim-emb")
    config["d_ff"] = config.get("transformer-dim-ffn")
    return config
