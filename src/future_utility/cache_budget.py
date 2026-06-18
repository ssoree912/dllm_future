from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch

from .teachers import TensorShapeError

D2CACHE_DEFAULT_KEEP_COUNT: Final = 32


@dataclass(frozen=True, slots=True)
class CacheBudgetError(ValueError):
    keep_count: int

    def __str__(self) -> str:
        return "keep_count must be > 0"


def topk_keep_indices_by_count(scores: torch.Tensor, *, keep_count: int) -> torch.Tensor:
    if scores.dim() != 2:
        raise TensorShapeError("scores", "rank 2", tuple(scores.shape))
    if scores.size(-1) <= 0:
        raise TensorShapeError("scores", "[layers, candidates>0]", tuple(scores.shape))
    validate_keep_count(keep_count)
    capped_count = min(keep_count, int(scores.size(-1)))
    ranked = torch.argsort(scores, dim=-1, descending=True, stable=True)
    selected = ranked[..., :capped_count]
    return selected.sort(dim=-1).values


def validate_keep_count(keep_count: int) -> None:
    if keep_count <= 0:
        raise CacheBudgetError(keep_count)
