from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Final

import torch

_EPS: Final = 1e-12


class TeacherName(str, Enum):
    ATTENTION = "attention"
    GRADIENT = "gradient"
    LOO = "loo"


@dataclass(frozen=True, slots=True)
class TensorShapeError(ValueError):
    name: str
    expected: str
    actual: tuple[int, ...]

    def __str__(self) -> str:
        return f"{self.name} expected {self.expected}, got shape {self.actual}"


@dataclass(frozen=True, slots=True)
class RetentionRangeError(ValueError):
    retention: float

    def __str__(self) -> str:
        return "retention must be in (0, 1]"


@dataclass(frozen=True, slots=True)
class TeacherScores:
    teacher: TeacherName
    raw: torch.Tensor
    normalized: torch.Tensor


def normalize_scores(raw_scores: torch.Tensor) -> torch.Tensor:
    _expect_rank("raw_scores", raw_scores, 2)
    if raw_scores.size(-1) == 0:
        raise TensorShapeError("raw_scores", "[layers, candidates>0]", tuple(raw_scores.shape))
    positive = raw_scores.to(torch.float32).clamp_min(0.0)
    totals = positive.sum(dim=-1, keepdim=True)
    uniform = torch.full_like(positive, 1.0 / positive.size(-1))
    scaled = positive / totals.clamp_min(_EPS)
    return torch.where(totals > _EPS, scaled, uniform)


def build_attention_teacher(
    attention: torch.Tensor,
    candidate_indices: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
    value_norms: torch.Tensor | None = None,
) -> TeacherScores:
    _expect_rank("attention", attention, 4)
    candidates = _candidate_indices(candidate_indices, attention.size(-1), attention.device)
    weights = _token_weights(token_weights, attention.size(1), attention.device)
    selected = attention.to(torch.float32).index_select(dim=-1, index=candidates)
    raw = (selected.mean(dim=2) * weights[None, :, None]).sum(dim=1)
    if value_norms is not None:
        _expect_rank("value_norms", value_norms, 2)
        raw = raw * value_norms.to(device=raw.device, dtype=raw.dtype).index_select(
            dim=-1,
            index=candidates,
        )
    return TeacherScores(
        teacher=TeacherName.ATTENTION,
        raw=raw,
        normalized=normalize_scores(raw),
    )


def build_gradient_teacher(
    key_grads: torch.Tensor,
    value_grads: torch.Tensor,
    candidate_indices: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
) -> TeacherScores:
    _expect_rank("key_grads", key_grads, 4)
    _expect_rank("value_grads", value_grads, 4)
    if key_grads.shape != value_grads.shape:
        raise TensorShapeError("value_grads", str(tuple(key_grads.shape)), tuple(value_grads.shape))
    candidates = _candidate_indices(candidate_indices, key_grads.size(2), key_grads.device)
    weights = _token_weights(token_weights, key_grads.size(1), key_grads.device)
    sensitivity = key_grads.norm(dim=-1) + value_grads.norm(dim=-1)
    selected = sensitivity.to(torch.float32).index_select(dim=-1, index=candidates)
    raw = (selected * weights[None, :, None]).sum(dim=1)
    return TeacherScores(
        teacher=TeacherName.GRADIENT,
        raw=raw,
        normalized=normalize_scores(raw),
    )


def build_loo_teacher(
    divergence: torch.Tensor,
    candidate_indices: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
) -> TeacherScores:
    _expect_rank("divergence", divergence, 3)
    candidates = _candidate_indices(candidate_indices, divergence.size(2), divergence.device)
    weights = _token_weights(token_weights, divergence.size(1), divergence.device)
    selected = divergence.to(torch.float32).index_select(dim=-1, index=candidates)
    raw = (selected * weights[None, :, None]).sum(dim=1)
    return TeacherScores(
        teacher=TeacherName.LOO,
        raw=raw,
        normalized=normalize_scores(raw),
    )


def topk_keep_indices(scores: torch.Tensor, *, retention: float) -> torch.Tensor:
    _expect_rank("scores", scores, 2)
    keep_count = _retention_to_count(retention, scores.size(-1))
    ranked = torch.argsort(scores, dim=-1, descending=True, stable=True)
    selected = ranked[..., :keep_count]
    return selected.sort(dim=-1).values


def topk_keep_mask(scores: torch.Tensor, *, retention: float) -> torch.Tensor:
    keep_indices = topk_keep_indices(scores, retention=retention)
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(dim=-1, index=keep_indices, value=True)


def validate_retention(retention: float) -> None:
    if retention <= 0.0 or retention > 1.0:
        raise RetentionRangeError(retention)


def _retention_to_count(retention: float, candidate_count: int) -> int:
    validate_retention(retention)
    if candidate_count <= 0:
        raise TensorShapeError("scores", "[layers, candidates>0]", (candidate_count,))
    return max(1, math.ceil(retention * candidate_count))


def _expect_rank(name: str, tensor: torch.Tensor, rank: int) -> None:
    if tensor.dim() != rank:
        raise TensorShapeError(name, f"rank {rank}", tuple(tensor.shape))


def _candidate_indices(indices: torch.Tensor, width: int, device: torch.device) -> torch.Tensor:
    _expect_rank("candidate_indices", indices, 1)
    if indices.numel() == 0:
        raise TensorShapeError("candidate_indices", "[candidates>0]", tuple(indices.shape))
    moved = indices.to(device=device, dtype=torch.long)
    if torch.any((moved < 0) | (moved >= width)):
        raise TensorShapeError("candidate_indices", f"values in [0, {width})", tuple(indices.shape))
    return moved


def _token_weights(
    token_weights: torch.Tensor | None,
    decode_count: int,
    device: torch.device,
) -> torch.Tensor:
    if token_weights is None:
        return torch.ones(decode_count, dtype=torch.float32, device=device)
    _expect_rank("token_weights", token_weights, 1)
    if token_weights.numel() != decode_count:
        raise TensorShapeError("token_weights", f"[{decode_count}]", tuple(token_weights.shape))
    return token_weights.to(device=device, dtype=torch.float32)
