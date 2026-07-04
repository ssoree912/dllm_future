from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite

import torch

from .records import RecordSchemaError


@dataclass(frozen=True, slots=True)
class TwoStudentPolicyConfig:
    batch_size: int
    prompt_length: int
    response_length: int
    refresh_budget: int
    retention_ratio: float | None = None
    retention_keep_count: int | None = None
    refresh_threshold: float = 0.0
    active_query_positions: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _expect_positive_int("batch_size", self.batch_size)
        _expect_nonnegative_int("prompt_length", self.prompt_length)
        _expect_positive_int("response_length", self.response_length)
        _expect_positive_int("refresh_budget", self.refresh_budget)
        _expect_finite_float("refresh_threshold", self.refresh_threshold)
        has_ratio = self.retention_ratio is not None
        has_count = self.retention_keep_count is not None
        if has_ratio == has_count:
            raise RecordSchemaError("retention budget", "exactly one of ratio/count", str((has_ratio, has_count)))
        if self.retention_ratio is not None:
            _expect_finite_float("retention_ratio", self.retention_ratio)
            if self.retention_ratio <= 0.0 or self.retention_ratio > 1.0:
                raise RecordSchemaError("retention_ratio", "(0, 1]", str(self.retention_ratio))
        if self.retention_keep_count is not None:
            _expect_positive_int("retention_keep_count", self.retention_keep_count)
        _expect_unique_positions("active_query_positions", self.active_query_positions)
        _expect_positions_in_bounds("active_query_positions", self.active_query_positions, self.total_length)

    @property
    def total_length(self) -> int:
        return self.prompt_length + self.response_length


@dataclass(frozen=True, slots=True)
class TwoStudentPolicyDecision:
    config: TwoStudentPolicyConfig
    candidate_positions: tuple[int, ...]
    candidate_scores: torch.Tensor
    kept_candidate_positions: tuple[int, ...]
    dropped_candidate_positions: tuple[int, ...]
    keep_mask: torch.Tensor

    def __post_init__(self) -> None:
        _expect_rank("candidate_scores", self.candidate_scores, 1)
        if self.candidate_scores.numel() != len(self.candidate_positions):
            raise RecordSchemaError("candidate_scores", str((len(self.candidate_positions),)), tuple(self.candidate_scores.shape))
        _expect_mask_shape("keep_mask", self.keep_mask, self.config)


def aggregate_layer_retention_scores(retention_scores: torch.Tensor, candidate_positions: torch.Tensor) -> torch.Tensor:
    _expect_rank("retention_scores", retention_scores, 2)
    _expect_floating("retention_scores", retention_scores)
    positions = _parse_candidate_positions(candidate_positions)
    if retention_scores.size(0) <= 0:
        raise RecordSchemaError("retention_scores", "rank 2 [layers>0, candidates]", tuple(retention_scores.shape))
    if retention_scores.size(1) != len(positions):
        raise RecordSchemaError("retention_scores", f"{len(positions)} candidates", tuple(retention_scores.shape))
    finite_mask = torch.isfinite(retention_scores)
    finite_counts = finite_mask.sum(dim=0)
    finite_values = torch.where(finite_mask, retention_scores, torch.zeros_like(retention_scores))
    summed = finite_values.sum(dim=0)
    safe_counts = finite_counts.clamp_min(1).to(dtype=retention_scores.dtype)
    means = summed / safe_counts
    return torch.where(finite_counts > 0, means, torch.full_like(means, float("-inf"))).to(dtype=torch.float32)


def select_retention_keep_mask(
    retention_scores: torch.Tensor,
    candidate_positions: torch.Tensor,
    config: TwoStudentPolicyConfig,
) -> TwoStudentPolicyDecision:
    positions = _parse_candidate_positions(candidate_positions)
    _expect_positions_in_bounds("candidate_positions", positions, config.total_length)
    candidate_scores = aggregate_layer_retention_scores(retention_scores, candidate_positions)
    protected = _protected_positions(config)
    protected_indices = tuple(index for index, position in enumerate(positions) if position in protected)
    selectable_indices = tuple(index for index, position in enumerate(positions) if position not in protected and torch.isfinite(candidate_scores[index]))
    keep_count = _retention_keep_count(config, len(positions))
    selected_indices = _select_top_indices(candidate_scores, selectable_indices, keep_count)
    kept_indices = tuple(sorted((*protected_indices, *selected_indices)))
    kept_positions = tuple(positions[index] for index in kept_indices)
    dropped_positions = tuple(position for index, position in enumerate(positions) if index not in kept_indices)
    keep_mask = _base_keep_mask(config)
    _scatter_positions(keep_mask, kept_positions, config)
    return TwoStudentPolicyDecision(
        config=config,
        candidate_positions=positions,
        candidate_scores=candidate_scores,
        kept_candidate_positions=kept_positions,
        dropped_candidate_positions=dropped_positions,
        keep_mask=keep_mask,
    )


def _select_top_indices(scores: torch.Tensor, indices: tuple[int, ...], keep_count: int) -> tuple[int, ...]:
    if not indices:
        return ()
    ranked = sorted(indices, key=lambda index: (-float(scores[index].item()), index))
    return tuple(sorted(ranked[:keep_count]))


def _retention_keep_count(config: TwoStudentPolicyConfig, candidate_count: int) -> int:
    if config.retention_keep_count is not None:
        return min(config.retention_keep_count, candidate_count)
    if config.retention_ratio is None:
        raise RecordSchemaError("retention budget", "ratio/count", "missing")
    keep_count = floor(candidate_count * config.retention_ratio)
    if keep_count <= 0:
        raise RecordSchemaError("retention_keep_count", "> 0 after ratio", str(keep_count))
    return keep_count


def _base_keep_mask(config: TwoStudentPolicyConfig) -> torch.Tensor:
    mask = torch.zeros((config.batch_size, config.response_length), dtype=torch.bool)
    _scatter_positions(mask, config.active_query_positions, config)
    return mask


def _scatter_positions(mask: torch.Tensor, positions: tuple[int, ...], config: TwoStudentPolicyConfig) -> None:
    for position in positions:
        if position < config.prompt_length:
            continue
        response_position = position - config.prompt_length
        if response_position < 0 or response_position >= config.response_length:
            raise RecordSchemaError("candidate_positions", f"values in [0, {config.total_length})", str(position))
        mask[:, response_position] = True


def _protected_positions(config: TwoStudentPolicyConfig) -> frozenset[int]:
    return frozenset((*range(config.prompt_length), *config.active_query_positions))


def _parse_candidate_positions(candidate_positions: torch.Tensor) -> tuple[int, ...]:
    _expect_rank("candidate_positions", candidate_positions, 1)
    if candidate_positions.numel() <= 0:
        raise RecordSchemaError("candidate_positions", "non-empty rank 1", tuple(candidate_positions.shape))
    if not _is_integer_tensor(candidate_positions):
        raise RecordSchemaError("candidate_positions", "integer tensor", str(candidate_positions.dtype))
    positions = tuple(int(position) for position in candidate_positions.tolist())
    _expect_unique_positions("candidate_positions", positions)
    return positions


def _expect_mask_shape(name: str, value: torch.Tensor, config: TwoStudentPolicyConfig) -> None:
    _expect_rank(name, value, 2)
    if tuple(value.shape) != (config.batch_size, config.response_length):
        raise RecordSchemaError(name, str((config.batch_size, config.response_length)), tuple(value.shape))
    if value.dtype != torch.bool:
        raise RecordSchemaError(name, "torch.bool", str(value.dtype))


def _expect_rank(name: str, value: torch.Tensor, rank: int) -> None:
    if value.dim() != rank:
        raise RecordSchemaError(name, f"rank {rank}", tuple(value.shape))


def _expect_floating(name: str, value: torch.Tensor) -> None:
    if not torch.is_floating_point(value):
        raise RecordSchemaError(name, "floating tensor", str(value.dtype))


def _is_integer_tensor(value: torch.Tensor) -> bool:
    return value.dtype != torch.bool and not torch.is_floating_point(value) and not torch.is_complex(value)


def _expect_finite_float(name: str, value: float) -> None:
    if not isfinite(value):
        raise RecordSchemaError(name, "finite float", str(value))


def _expect_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise RecordSchemaError(name, "positive int", str(value))


def _expect_nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RecordSchemaError(name, "non-negative int", str(value))


def _expect_unique_positions(name: str, positions: tuple[int, ...]) -> None:
    if len(set(positions)) != len(positions):
        raise RecordSchemaError(name, "unique positions", str(positions))


def _expect_positions_in_bounds(name: str, positions: tuple[int, ...], upper_bound: int) -> None:
    invalid = tuple(position for position in positions if position < 0 or position >= upper_bound)
    if invalid:
        raise RecordSchemaError(name, f"values in [0, {upper_bound})", str(invalid))
