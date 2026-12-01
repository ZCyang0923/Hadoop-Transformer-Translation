"""单句 Beam Search，可选增强解码方式。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def beam_decode(model, source_ids: torch.Tensor, bos_id: int, eos_id: int,
                beam_size: int = 4, max_generation_length: int = 128,
                length_penalty: float = 0.6) -> list[int]:
    if source_ids.dim() == 1:
        source_ids = source_ids.unsqueeze(0)
    was_training = model.training
    model.eval()
    memory = model.encode(source_ids)
    beams = [([bos_id], 0.0, False)]
    limit = min(max_generation_length, model.config.max_length - 1)
    for _ in range(limit):
        candidates = []
        for tokens, score, finished in beams:
            if finished:
                candidates.append((tokens, score, True))
                continue
            target = torch.tensor([tokens], dtype=torch.long, device=source_ids.device)
            logits = model.decode(target, memory, source_ids)[:, -1, :]
            next_scores, next_ids = F.log_softmax(logits, dim=-1).topk(beam_size, dim=-1)
            for token_score, token_id in zip(next_scores[0].tolist(), next_ids[0].tolist()):
                new_tokens = tokens + [int(token_id)]
                candidates.append((new_tokens, score + float(token_score), int(token_id) == eos_id))
        def rank(item):
            tokens, score, _ = item
            length = max(1, len(tokens) - 1)
            return score / (length ** length_penalty)
        beams = sorted(candidates, key=rank, reverse=True)[:beam_size]
        if all(item[2] for item in beams):
            break
    if was_training:
        model.train()
    return max(beams, key=lambda item: item[1] / (max(1, len(item[0]) - 1) ** length_penalty))[0]
