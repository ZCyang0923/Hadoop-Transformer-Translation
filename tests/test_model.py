import torch
import torch.nn.functional as F

from src.model.attention import causal_mask, decoder_self_attention_mask, padding_mask
from src.model.transformer import Transformer, TransformerConfig


def test_padding_mask_marks_only_pad_keys():
    tokens = torch.tensor([[2, 4, 0], [2, 5, 6]])
    mask = padding_mask(tokens, pad_id=0)
    assert mask.shape == (2, 1, 1, 3)
    assert mask[0, 0, 0].tolist() == [False, False, True]
    assert not mask[1].any()


def test_causal_and_decoder_masks_block_future_and_padding():
    mask = causal_mask(4)
    assert mask.shape == (1, 1, 4, 4)
    assert mask[0, 0].tolist() == [
        [False, True, True, True],
        [False, False, True, True],
        [False, False, False, True],
        [False, False, False, False],
    ]
    tokens = torch.tensor([[2, 7, 0]])
    combined = decoder_self_attention_mask(tokens)
    assert combined[0, 0, 0].tolist() == [False, True, True]
    assert combined[0, 0, 2, 2].item() is True


def test_transformer_encoder_decoder_cross_attention_and_loss_shapes():
    config = TransformerConfig(vocab_size=32, d_model=16, num_heads=4,
                              encoder_layers=1, decoder_layers=1,
                              d_ff=32, dropout=0.0, max_length=8)
    model = Transformer(config)
    source = torch.tensor([[2, 5, 6, 3, 0], [2, 7, 3, 0, 0]])
    target_in = torch.tensor([[2, 8, 9, 0], [2, 4, 0, 0]])
    target_out = torch.tensor([[8, 9, 3, 0], [4, 3, 0, 0]])
    logits = model(source, target_in)
    assert logits.shape == (2, 4, 32)
    cross_mask = padding_mask(source)
    assert cross_mask.shape == (2, 1, 1, 5)
    assert cross_mask[0, 0, 0, 4].item() is True
    loss = F.cross_entropy(logits.reshape(-1, 32), target_out.reshape(-1),
                           ignore_index=config.pad_id)
    assert torch.isfinite(loss)
    loss.backward()
