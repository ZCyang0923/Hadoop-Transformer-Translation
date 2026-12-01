import json
from pathlib import Path
import tempfile
import uuid

import sentencepiece as spm

from src.tokenizer.tokenizer import SharedTokenizer


def test_sentencepiece_special_tokens_encode_decode(tmp_path):
    work = Path(__file__).resolve().parents[1] / "work"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="test_spm_" + uuid.uuid4().hex, dir=str(work)) as temp:
        source = Path(temp) / "train.txt"
        source.write_text("Hello, world!\n你好，世界！\n" * 20, encoding="utf-8")
        prefix = Path(temp) / "tiny"
        spm.SentencePieceTrainer.train(
            input=str(source), model_prefix=str(prefix), vocab_size=32,
            model_type="bpe", pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            hard_vocab_limit=False, normalization_rule_name="identity", minloglevel=2,
        )
        tokenizer = SharedTokenizer(str(prefix) + ".model")
        ids = tokenizer.encode("你好，世界！", add_bos_eos=True)
        assert ids[0] == tokenizer.bos_id
        assert ids[-1] == tokenizer.eos_id
        assert tokenizer.pad_id == 0
        assert tokenizer.unk_id == 1
        assert tokenizer.decode(ids) == "你好，世界！"
