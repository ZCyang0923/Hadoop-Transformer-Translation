"""需要真实本地 OPUS-MT 权重的集成测试；无转换模型时明确跳过。"""

import importlib.util
from pathlib import Path

import pytest

from src.inference.opus_mt import OpusMTTranslator

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/config.example.yaml"


@pytest.fixture(scope="module")
def opus_translator():
    if importlib.util.find_spec("ctranslate2") is None:
        pytest.skip("当前 Python 环境未安装 CTranslate2")
    from src.utils.config import load_config
    local = load_config(CONFIG)["local"]
    if not Path(local["opus_model_path"]).is_dir() or not Path(local["opus_converted_path"]).is_dir():
        pytest.skip("本地 Marian/CTranslate2 模型尚未准备")
    return OpusMTTranslator(config_path=CONFIG, device="cpu")


def test_local_opus_mt_loads_and_translates_chinese(opus_translator):
    translation = opus_translator.translate("你好，很高兴认识你。")
    assert translation.strip()
    assert any(char.isascii() and char.isalpha() for char in translation)


def test_local_opus_mt_batch_preserves_order_and_empty_items(opus_translator):
    sources = ["今天天气很好。", "", "我想学习机器翻译。"]
    translations = opus_translator.translate_batch(sources)
    assert len(translations) == len(sources)
    assert translations[1] == ""
    assert all(translations[i].strip() for i in (0, 2))


def test_local_opus_mt_splits_long_source(opus_translator):
    translation = opus_translator.translate("我喜欢机器翻译" * 100)
    assert translation.strip()
    assert any(char.isascii() and char.isalpha() for char in translation)
