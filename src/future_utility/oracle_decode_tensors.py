from __future__ import annotations

import torch
import torch.nn.functional as F


def synthetic_hidden_states(
    input_ids: torch.Tensor,
    layer_indices: tuple[int, ...],
    hidden_dim: int,
) -> torch.Tensor:
    positions = torch.arange(input_ids.numel(), dtype=torch.float32)
    dims = torch.arange(hidden_dim, dtype=torch.float32)
    layers = []
    for layer_idx in layer_indices:
        base = input_ids.to(torch.float32).unsqueeze(-1)
        layer = (base + positions.unsqueeze(-1) + dims + float(layer_idx + 1)) / 100.0
        layers.append(layer)
    return torch.stack(layers, dim=0)


def synthetic_attention(
    layer_indices: tuple[int, ...],
    decode_count: int,
    num_heads: int,
    seq_len: int,
) -> torch.Tensor:
    positions = torch.arange(seq_len, dtype=torch.float32)
    layers = []
    for layer_idx in layer_indices:
        decode_rows = []
        for decode_idx in range(decode_count):
            heads = []
            for head_idx in range(num_heads):
                scores = positions + float(layer_idx + decode_idx + head_idx + 1)
                heads.append(F.softmax(scores, dim=-1))
            decode_rows.append(torch.stack(heads, dim=0))
        layers.append(torch.stack(decode_rows, dim=0))
    return torch.stack(layers, dim=0)


def synthetic_kv_states(
    input_ids: torch.Tensor,
    layer_indices: tuple[int, ...],
    num_heads: int,
    hidden_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = hidden_dim // num_heads
    hidden = synthetic_hidden_states(input_ids, layer_indices, hidden_dim).reshape(
        len(layer_indices),
        input_ids.numel(),
        num_heads,
        head_dim,
    )
    key = hidden.permute(0, 2, 1, 3).contiguous()
    value = (hidden + 0.5).permute(0, 2, 1, 3).contiguous()
    return key, value


def synthetic_logits(
    decode_ids: list[int],
    decode_count: int,
    vocab_size: int,
) -> torch.Tensor:
    logits = torch.zeros((decode_count, vocab_size), dtype=torch.float32)
    for row, token_id in enumerate(decode_ids):
        logits[row, token_id % vocab_size] = 4.0
    return logits
