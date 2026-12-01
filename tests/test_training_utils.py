import json

import torch

from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.dataset import (ParallelTokenDataset, StreamingParallelTokenDataset,
                                  collate_parallel)
from src.model.transformer import Transformer, TransformerConfig


def test_directional_dataset_and_padding(tmp_path):
    path = tmp_path / "tokens.jsonl"
    path.write_text(
        json.dumps({"id": 4, "en_ids": [2, 8, 3], "zh_ids": [2, 7, 6, 3]}) + "\n"
        + json.dumps({"id": 5, "en_ids": [2, 9, 3], "zh_ids": [2, 5, 3]}) + "\n",
        encoding="utf-8")
    en_zh = ParallelTokenDataset(path, "en-zh")
    zh_en = ParallelTokenDataset(path, "zh-en")
    ids, src, tgt = collate_parallel([en_zh[0], en_zh[1]])
    assert ids.tolist() == [4, 5]
    assert src.shape == (2, 3)
    assert tgt.shape == (2, 4)
    assert tgt[1, -1].item() == 0
    assert zh_en[0][1] == [2, 7, 6, 3]
    assert zh_en[0][2] == [2, 8, 3]


def test_checkpoint_save_and_load(tmp_path):
    config = TransformerConfig(vocab_size=16, d_model=8, num_heads=2,
                               encoder_layers=1, decoder_layers=1, d_ff=16,
                               dropout=0.0, max_length=8)
    model = Transformer(config)
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, 3, 1.25, config.to_dict())
    expected = {key: value.clone() for key, value in model.state_dict().items()}
    restored = Transformer(config)
    result = load_checkpoint(path, restored, map_location="cpu")
    assert result["epoch"] == 3
    assert result["best_validation_loss"] == 1.25
    assert all(torch.equal(expected[k], restored.state_dict()[k]) for k in expected)


def test_streaming_dataset_and_sequence_truncation(tmp_path):
    path = tmp_path / "large_tokens.jsonl"
    rows = [{"id": i, "en_ids": [2, 4, 5, 6, 3], "zh_ids": [2, 7, 8, 3]}
            for i in range(1, 9)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    dataset = StreamingParallelTokenDataset(path, "en-zh", shuffle_buffer=3, seed=42)
    observed = list(dataset)
    assert len(dataset) == 8
    assert {row[0] for row in observed} == set(range(1, 9))
    _, src, tgt = collate_parallel(observed[:2], max_length=3)
    assert src.shape[1] == 3 and tgt.shape[1] == 3
    assert src[:, -1].tolist() == [3, 3]
