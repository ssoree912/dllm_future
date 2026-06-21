from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch

from .records import RecordSchemaError

ATTENTION_LOGITS_RANK: Final = 4


@dataclass(frozen=True, slots=True)
class StageAVisibilityConfig:
    active_query_positions: tuple[int, ...]
    candidate_positions: tuple[int, ...]
    retained_candidate_positions: tuple[int, ...] | None = None
    evicted_candidate_positions: tuple[int, ...] | None = None
    protected_prompt_positions: tuple[int, ...] = ()
    protected_active_positions: tuple[int, ...] = ()
    layer_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        _expect_position_tuple("active_query_positions", self.active_query_positions)
        _expect_position_tuple("candidate_positions", self.candidate_positions)
        _expect_position_tuple("protected_prompt_positions", self.protected_prompt_positions)
        _expect_position_tuple("protected_active_positions", self.protected_active_positions)
        _expect_optional_position_tuple("retained_candidate_positions", self.retained_candidate_positions)
        _expect_optional_position_tuple("evicted_candidate_positions", self.evicted_candidate_positions)
        _expect_optional_position_tuple("layer_indices", self.layer_indices)
        if self.retained_candidate_positions is not None and self.evicted_candidate_positions is not None:
            raise RecordSchemaError("visibility candidates", "retained or evicted positions, not both", "both")
        _expect_subset("retained_candidate_positions", self.retained_candidate_positions, self.candidate_positions)
        _expect_subset("evicted_candidate_positions", self.evicted_candidate_positions, self.candidate_positions)
        protected = (*self.protected_prompt_positions, *self.protected_active_positions)
        _expect_disjoint("evicted_candidate_positions", self.evicted_positions, protected)

    @property
    def evicted_positions(self) -> tuple[int, ...]:
        if self.evicted_candidate_positions is not None:
            return self.evicted_candidate_positions
        if self.retained_candidate_positions is None:
            return ()
        retained = set(self.retained_candidate_positions)
        return tuple(position for position in self.candidate_positions if position not in retained)


def build_visibility_mask(attention_logits: torch.Tensor, config: StageAVisibilityConfig) -> torch.Tensor:
    if attention_logits.dim() != ATTENTION_LOGITS_RANK:
        raise RecordSchemaError("attention_logits", "rank 4 [layers, heads, query, key]", tuple(attention_logits.shape))
    if not torch.is_floating_point(attention_logits):
        raise RecordSchemaError("attention_logits", "floating tensor", str(attention_logits.dtype))
    layer_indices = _selected_layers(config, layer_count=int(attention_logits.size(0)))
    _expect_positions_in_range("active_query_positions", config.active_query_positions, int(attention_logits.size(2)))
    _expect_positions_in_range("candidate_positions", config.candidate_positions, int(attention_logits.size(3)))
    _expect_positions_in_range("protected_prompt_positions", config.protected_prompt_positions, int(attention_logits.size(3)))
    _expect_positions_in_range("protected_active_positions", config.protected_active_positions, int(attention_logits.size(3)))
    if not config.evicted_positions:
        return torch.zeros_like(attention_logits)
    _expect_positions_in_range("evicted_candidate_positions", config.evicted_positions, int(attention_logits.size(3)))
    mask = torch.zeros_like(attention_logits)
    minus_inf = torch.tensor(float("-inf"), dtype=attention_logits.dtype, device=attention_logits.device)
    for layer_idx in layer_indices:
        for query_position in config.active_query_positions:
            mask[layer_idx, :, query_position, config.evicted_positions] = minus_inf
    return mask


def apply_visibility_intervention(attention_logits: torch.Tensor, config: StageAVisibilityConfig) -> torch.Tensor:
    return attention_logits + build_visibility_mask(attention_logits, config)


def assert_visibility_preserves_input_ids(before_input_ids: torch.Tensor, after_input_ids: torch.Tensor) -> None:
    if before_input_ids.shape != after_input_ids.shape or before_input_ids.dtype != after_input_ids.dtype:
        raise RecordSchemaError("input_ids", "visibility intervention must not change input_ids", "changed")
    if not torch.equal(before_input_ids, after_input_ids):
        raise RecordSchemaError("input_ids", "visibility intervention must not change input_ids", "changed")


def _selected_layers(config: StageAVisibilityConfig, *, layer_count: int) -> tuple[int, ...]:
    layer_indices = tuple(range(layer_count)) if config.layer_indices is None else config.layer_indices
    _expect_positions_in_range("layer_indices", layer_indices, layer_count)
    return layer_indices


def _expect_position_tuple(name: str, values: tuple[int, ...]) -> None:
    if not isinstance(values, tuple):
        raise RecordSchemaError(name, "tuple[int, ...]", type(values).__name__)
    invalid = tuple(value for value in values if isinstance(value, bool) or not isinstance(value, int) or value < 0)
    if invalid:
        raise RecordSchemaError(name, "non-negative int positions", invalid)
    if len(set(values)) != len(values):
        raise RecordSchemaError(name, "unique positions", values)


def _expect_optional_position_tuple(name: str, values: tuple[int, ...] | None) -> None:
    if values is not None:
        _expect_position_tuple(name, values)


def _expect_subset(name: str, values: tuple[int, ...] | None, candidates: tuple[int, ...]) -> None:
    if values is None:
        return
    unknown = tuple(value for value in values if value not in candidates)
    if unknown:
        raise RecordSchemaError(name, "known candidate positions", unknown)


def _expect_disjoint(name: str, left: tuple[int, ...], right: tuple[int, ...]) -> None:
    overlap = tuple(sorted(set(left) & set(right)))
    if overlap:
        raise RecordSchemaError(name, "disjoint from protected positions", overlap)


def _expect_positions_in_range(name: str, values: tuple[int, ...], upper_bound: int) -> None:
    invalid = tuple(value for value in values if value >= upper_bound)
    if invalid:
        raise RecordSchemaError(name, f"values in [0, {upper_bound})", invalid)
