"""YAML 配置读取；不打印或记录密码类字段。"""

from pathlib import Path

import yaml


def load_config(path=None):
    project_root = Path(__file__).resolve().parents[2]
    if path is None:
        private_config = project_root / "config/config.yaml"
        path = private_config if private_config.exists() else project_root / "config/config.example.yaml"
    path = Path(path)
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError("配置文件根节点必须是 YAML mapping")
    return config
