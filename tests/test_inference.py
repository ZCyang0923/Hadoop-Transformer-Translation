import json
from pathlib import Path
import tempfile
import uuid

import sentencepiece as spm
import torch

from src.inference.beam_search import beam_decode
from src.inference.greedy_search import greedy_decode, greedy_decode_batch
from src.inference.translator import Translator
from src.model.transformer import Transformer, TransformerConfig
from src.training.checkpoint import save_checkpoint


def test_greedy_and_beam_decoding_are_length_bounded():
    config = TransformerConfig(vocab_size=24, d_model=8, num_heads=2,
                               encoder_layers=1, decoder_layers=1,
                               d_ff=16, dropout=0.0, max_length=8)
    model = Transformer(config)
    source = torch.tensor([[2, 5, 3]])
    greedy = greedy_decode(model, source, bos_id=2, eos_id=3, max_generation_length=5)
    beam = beam_decode(model, source, bos_id=2, eos_id=3, beam_size=2,
                       max_generation_length=5)
    batch = greedy_decode_batch(model, torch.tensor([[2, 5, 3], [2, 6, 3]]),
                                bos_id=2, eos_id=3, max_generation_length=5)
    assert greedy[0] == 2 and len(greedy) <= 6
    assert beam[0] == 2 and len(beam) <= 6
    assert len(batch) == 2 and all(row[0] == 2 and len(row) <= 6 for row in batch)


def test_translator_loads_checkpoint_for_both_directions(tmp_path):
    work = Path(__file__).resolve().parents[1] / "work"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="test_translate_" + uuid.uuid4().hex,
                                     dir=str(work)) as temp:
        root = Path(temp)
        text_file, prefix = root / "sp.txt", root / "sp"
        text_file.write_text("Hello world.\n你好世界。\n" * 30, encoding="utf-8")
        spm.SentencePieceTrainer.train(
            input=str(text_file), model_prefix=str(prefix), vocab_size=32,
            model_type="bpe", pad_id=0, unk_id=1, bos_id=2, eos_id=3,
            hard_vocab_limit=False, normalization_rule_name="identity", minloglevel=2)
        config = TransformerConfig(vocab_size=32, d_model=8, num_heads=2,
                                   encoder_layers=1, decoder_layers=1,
                                   d_ff=16, dropout=0.0, max_length=8)
        model = Transformer(config)
        optimizer = torch.optim.AdamW(model.parameters())
        checkpoint = root / "model.pt"
        save_checkpoint(checkpoint, model, optimizer, 1, 1.0, config.to_dict())
        for direction, sentence in (("en-zh", "Hello world."), ("zh-en", "你好世界。")):
            translator = Translator(checkpoint, str(prefix) + ".model", direction, device="cpu")
            output = translator.translate(sentence, max_generation_length=4)
            assert isinstance(output, str)
