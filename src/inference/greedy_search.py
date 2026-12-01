"""贪心解码：每一步选择概率最高的下一个子词。"""

from __future__ import annotations

import torch


@torch.no_grad()
def greedy_decode(model, source_ids: torch.Tensor, bos_id: int, eos_id: int,
                  max_generation_length: int = 128) -> list[int]:
    if source_ids.dim() == 1:
        source_ids = source_ids.unsqueeze(0)
    was_training = model.training
    model.eval()
    memory = model.encode(source_ids)
    generated = torch.tensor([[bos_id]], dtype=torch.long, device=source_ids.device)
    limit = min(max_generation_length, model.config.max_length - 1)
    for _ in range(limit):
        logits = model.decode(generated, memory, source_ids)
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = torch.cat((generated, next_id), dim=1)
        if int(next_id.item()) == eos_id:
            break
    if was_training:
        model.train()
    return generated[0].tolist()


@torch.no_grad()
def greedy_decode_batch(model, source_ids: torch.Tensor, bos_id: int, eos_id: int,
                        pad_id: int = 0, max_generation_length: int = 128) -> list[list[int]]:
    """批量贪心解码；已生成 EOS 的行后续只补 PAD。"""
    if source_ids.dim() == 1:
        source_ids = source_ids.unsqueeze(0)
    was_training = model.training
    model.eval()
    memory = model.encode(source_ids)
    batch_size = source_ids.size(0)
    generated = torch.full((batch_size, 1), bos_id, dtype=torch.long, device=source_ids.device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=source_ids.device)
    limit = min(max_generation_length, model.config.max_length - 1)
    for _ in range(limit):
        logits = model.decode(generated, memory, source_ids)[:, -1, :]
        next_ids = logits.argmax(dim=-1)
        next_ids = torch.where(finished, torch.full_like(next_ids, pad_id), next_ids)
        generated = torch.cat((generated, next_ids[:, None]), dim=1)
        finished = finished | next_ids.eq(eos_id)
        if bool(finished.all()):
            break
    if was_training:
        model.train()
    return [row.tolist() for row in generated]
