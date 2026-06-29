from __future__ import annotations

from dataclasses import dataclass, replace
from math import floor, isfinite
from pathlib import Path

import torch

from .cache_budget import topk_keep_indices_by_count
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
    refreshed_candidate_positions: tuple[int, ...] = ()
    refresh_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        _expect_rank("candidate_scores", self.candidate_scores, 1)
        if self.candidate_scores.numel() != len(self.candidate_positions):
            raise RecordSchemaError("candidate_scores", str((len(self.candidate_positions),)), tuple(self.candidate_scores.shape))
        _expect_mask_shape("keep_mask", self.keep_mask, self.config)
        if self.refresh_mask is not None:
            _expect_mask_shape("refresh_mask", self.refresh_mask, self.config)
            if torch.any(self.refresh_mask & ~self.keep_mask):
                raise RecordSchemaError("refresh_mask", "<= keep_mask", "refreshes dropped token")


@dataclass(frozen=True, slots=True)
class TwoStudentRuntimeConfig:
    retention_checkpoint: str | Path
    refresh_checkpoint: str | Path
    retention_ratio: float | None = None
    retention_keep_count: int | None = None
    refresh_budget: int = 4
    refresh_threshold: float = 0.0
    full_refresh_period: int = 0

    def __post_init__(self) -> None:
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
        _expect_positive_int("refresh_budget", self.refresh_budget)
        _expect_finite_float("refresh_threshold", self.refresh_threshold)
        _expect_nonnegative_int("full_refresh_period", self.full_refresh_period)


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
    selectable_indices = tuple(
        index for index, position in enumerate(positions) if position not in protected and torch.isfinite(candidate_scores[index])
    )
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


def select_refresh_mask_after_retention(
    refresh_scores: torch.Tensor,
    decision: TwoStudentPolicyDecision,
) -> TwoStudentPolicyDecision:
    _expect_rank("refresh_scores", refresh_scores, 1)
    _expect_floating("refresh_scores", refresh_scores)
    if refresh_scores.numel() != len(decision.candidate_positions):
        raise RecordSchemaError("refresh_scores", str((len(decision.candidate_positions),)), tuple(refresh_scores.shape))
    kept = frozenset(decision.kept_candidate_positions)
    eligible_indices = tuple(
        index
        for index, position in enumerate(decision.candidate_positions)
        if _is_refresh_eligible(refresh_scores[index], decision.config) and position in kept
    )
    dropped_attempts = tuple(
        position
        for index, position in enumerate(decision.candidate_positions)
        if _is_refresh_eligible(refresh_scores[index], decision.config) and position not in kept
    )
    if dropped_attempts:
        raise RecordSchemaError("refresh_mask", "kept candidate positions only", str(dropped_attempts))
    selected_indices = _select_top_indices(refresh_scores, eligible_indices, decision.config.refresh_budget)
    refreshed_positions = tuple(decision.candidate_positions[index] for index in selected_indices)
    refresh_mask = torch.zeros_like(decision.keep_mask)
    _scatter_positions(refresh_mask, refreshed_positions, decision.config)
    return replace(
        decision,
        refreshed_candidate_positions=refreshed_positions,
        refresh_mask=refresh_mask,
    )


def _select_top_indices(scores: torch.Tensor, indices: tuple[int, ...], keep_count: int) -> tuple[int, ...]:
    if not indices:
        return ()
    index_tensor = torch.tensor(indices, dtype=torch.long, device=scores.device)
    selected_local = topk_keep_indices_by_count(scores.index_select(0, index_tensor).unsqueeze(0), keep_count=keep_count).squeeze(0)
    return tuple(indices[int(local_index)] for local_index in selected_local.tolist())


def _retention_keep_count(config: TwoStudentPolicyConfig, candidate_count: int) -> int:
    if config.retention_keep_count is not None:
        return min(config.retention_keep_count, candidate_count)
    if config.retention_ratio is None:
        raise RecordSchemaError("retention budget", "ratio/count", "missing")
    keep_count = floor(candidate_count * config.retention_ratio)
    if keep_count <= 0:
        raise RecordSchemaError("retention_keep_count", "> 0 after ratio", str(keep_count))
    return keep_count


def _is_refresh_eligible(score: torch.Tensor, config: TwoStudentPolicyConfig) -> bool:
    return bool(torch.isfinite(score).item() and score.item() > config.refresh_threshold and score.item() > 0.0)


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
    if value.dtype != torch.bool:
        raise RecordSchemaError(name, "torch.bool", str(value.dtype))
    expected_shape = (config.batch_size, config.response_length)
    if tuple(value.shape) != expected_shape:
        raise RecordSchemaError(name, str(expected_shape), tuple(value.shape))


def _expect_rank(name: str, value: torch.Tensor, rank: int) -> None:
    if value.dim() != rank:
        raise RecordSchemaError(name, f"rank {rank}", tuple(value.shape))


def _expect_floating(name: str, value: torch.Tensor) -> None:
    if not torch.is_floating_point(value):
        raise RecordSchemaError(name, "floating tensor", str(value.dtype))


def _is_integer_tensor(value: torch.Tensor) -> bool:
    return value.dtype in {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}


def _expect_positive_int(name: str, value: int) -> None:
    if value <= 0:
        raise RecordSchemaError(name, "> 0", str(value))


def _expect_nonnegative_int(name: str, value: int) -> None:
    if value < 0:
        raise RecordSchemaError(name, ">= 0", str(value))


def _expect_finite_float(name: str, value: float) -> None:
    if not isfinite(value):
        raise RecordSchemaError(name, "finite float", str(value))


def _expect_unique_positions(name: str, positions: tuple[int, ...]) -> None:
    if len(set(positions)) != len(positions):
        raise RecordSchemaError(name, "unique positions", str(positions))


def _expect_positions_in_bounds(name: str, positions: tuple[int, ...], upper_bound: int) -> None:
    invalid = tuple(position for position in positions if position < 0 or position >= upper_bound)
    if invalid:
        raise RecordSchemaError(name, f"values in [0, {upper_bound})", str(invalid))
