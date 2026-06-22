from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeAlias, assert_never

import torch

from .records import RecordSchemaError


@dataclass(frozen=True, slots=True)
class FullLayerPathRefresh:
    name: str = "full_layer_path"


@dataclass(frozen=True, slots=True)
class KVOnlyRefresh:
    name: str = "kv_only"


RefreshUnit: TypeAlias = FullLayerPathRefresh | KVOnlyRefresh


@dataclass(frozen=True, slots=True)
class StageBLayerPathCache:
    key_states: torch.Tensor
    value_states: torch.Tensor
    attention_outputs: torch.Tensor
    ffn_outputs: torch.Tensor
    hidden_states: torch.Tensor
    cache_age: torch.Tensor

    def __post_init__(self) -> None:
        component_shape = _expect_layer_component("key_states", self.key_states)
        for name, tensor in (
            ("value_states", self.value_states),
            ("attention_outputs", self.attention_outputs),
            ("ffn_outputs", self.ffn_outputs),
            ("hidden_states", self.hidden_states),
        ):
            _expect_shape(name, component_shape, _expect_layer_component(name, tensor))
        if self.cache_age.dim() != 2:
            raise RecordSchemaError("cache_age", "rank 2 [layers, positions]", tuple(self.cache_age.shape))
        if self.cache_age.dtype == torch.bool or torch.is_floating_point(self.cache_age):
            raise RecordSchemaError("cache_age", "integer tensor", str(self.cache_age.dtype))
        _expect_shape("cache_age", component_shape[:2], tuple(self.cache_age.shape))

    @property
    def sequence_length(self) -> int:
        return int(self.hidden_states.size(1))

    def with_refreshed_positions(
        self,
        fresh: StageBLayerPathCache,
        positions: tuple[int, ...],
    ) -> StageBLayerPathCache:
        _expect_compatible_cache(fresh, self)
        key_states = self.key_states.clone()
        value_states = self.value_states.clone()
        attention_outputs = self.attention_outputs.clone()
        ffn_outputs = self.ffn_outputs.clone()
        hidden_states = self.hidden_states.clone()
        cache_age = self.cache_age.clone()
        if positions:
            key_states[:, positions] = fresh.key_states[:, positions]
            value_states[:, positions] = fresh.value_states[:, positions]
            attention_outputs[:, positions] = fresh.attention_outputs[:, positions]
            ffn_outputs[:, positions] = fresh.ffn_outputs[:, positions]
            hidden_states[:, positions] = fresh.hidden_states[:, positions]
            cache_age[:, positions] = torch.zeros_like(cache_age[:, positions])
        return StageBLayerPathCache(
            key_states=key_states,
            value_states=value_states,
            attention_outputs=attention_outputs,
            ffn_outputs=ffn_outputs,
            hidden_states=hidden_states,
            cache_age=cache_age,
        )


@dataclass(frozen=True, slots=True)
class StageBLayerPathReplay:
    logits: torch.Tensor
    layer_path: StageBLayerPathCache

    def __post_init__(self) -> None:
        if self.logits.dim() != 2:
            raise RecordSchemaError("logits", "rank 2 [positions, vocab]", tuple(self.logits.shape))
        _expect_shape("logits positions", (self.layer_path.sequence_length,), (int(self.logits.size(0)),))


class StageBLayerPathModel(Protocol):
    def recompute_full_layer_path(self, input_ids: torch.Tensor) -> StageBLayerPathReplay: ...

    def logits_from_layer_path(self, layer_path: StageBLayerPathCache) -> torch.Tensor: ...


@dataclass(frozen=True, slots=True)
class StageBPartialRefreshRequest:
    input_ids: torch.Tensor
    current_cache: StageBLayerPathCache
    active_query_positions: tuple[int, ...]
    candidate_positions: tuple[int, ...] = ()
    base_refresh_positions: tuple[int, ...] | None = None
    singleton_candidate_position: int | None = None
    refresh_unit: RefreshUnit = FullLayerPathRefresh()

    def __post_init__(self) -> None:
        _expect_input_ids(self.input_ids)
        _expect_unique_nonnegative("active_query_positions", self.active_query_positions)
        _expect_unique_nonnegative("candidate_positions", self.candidate_positions)
        if self.base_refresh_positions is not None:
            _expect_unique_nonnegative("base_refresh_positions", self.base_refresh_positions)
        if self.singleton_candidate_position is not None:
            _expect_nonnegative_int("singleton_candidate_position", self.singleton_candidate_position)
            if self.singleton_candidate_position not in self.candidate_positions:
                raise RecordSchemaError(
                    "singleton_candidate_position",
                    "member of candidate_positions",
                    str(self.singleton_candidate_position),
                )
        _expect_full_layer_path_refresh(self.refresh_unit)

    @property
    def effective_base_refresh_positions(self) -> tuple[int, ...]:
        if self.base_refresh_positions is None:
            return self.active_query_positions
        return self.base_refresh_positions


@dataclass(frozen=True, slots=True)
class StageBPartialRefreshReplay:
    logits: torch.Tensor
    layer_path: StageBLayerPathCache
    refreshed_positions: tuple[int, ...]
    reused_candidate_positions: tuple[int, ...]


class StageBPartialRefreshExecutor:
    def __init__(self, model: StageBLayerPathModel) -> None:
        self._model = model

    def replay(self, request: StageBPartialRefreshRequest) -> StageBPartialRefreshReplay:
        sequence_length = _expect_replay_shapes(request)
        positions = _refresh_positions(request)
        _expect_positions_in_range("refresh positions", positions, sequence_length)
        dense = self._model.recompute_full_layer_path(request.input_ids)
        _expect_compatible_cache(dense.layer_path, request.current_cache)
        mixed_cache = request.current_cache.with_refreshed_positions(dense.layer_path, positions)
        logits = self._model.logits_from_layer_path(mixed_cache)
        _expect_shape("logits", tuple(dense.logits.shape), tuple(logits.shape))
        reused = tuple(position for position in request.candidate_positions if position not in positions)
        return StageBPartialRefreshReplay(
            logits=logits,
            layer_path=mixed_cache,
            refreshed_positions=positions,
            reused_candidate_positions=reused,
        )


def _refresh_positions(request: StageBPartialRefreshRequest) -> tuple[int, ...]:
    positions = {
        *request.active_query_positions,
        *request.effective_base_refresh_positions,
    }
    if request.singleton_candidate_position is not None:
        positions.add(request.singleton_candidate_position)
    return tuple(sorted(positions))


def _expect_full_layer_path_refresh(unit: RefreshUnit) -> None:
    match unit:
        case FullLayerPathRefresh():
            return
        case KVOnlyRefresh():
            raise RecordSchemaError("refresh_unit", "full layer path refresh", unit.name)
        case unreachable:
            assert_never(unreachable)


def _expect_replay_shapes(request: StageBPartialRefreshRequest) -> int:
    sequence_length = int(request.input_ids.numel())
    _expect_shape(
        "current_cache positions",
        (sequence_length,),
        (request.current_cache.sequence_length,),
    )
    return sequence_length


def _expect_layer_component(name: str, tensor: torch.Tensor) -> tuple[int, int, int]:
    if tensor.dim() != 3:
        raise RecordSchemaError(name, "rank 3 [layers, positions, width]", tuple(tensor.shape))
    if not torch.is_floating_point(tensor):
        raise RecordSchemaError(name, "floating tensor", str(tensor.dtype))
    return (int(tensor.size(0)), int(tensor.size(1)), int(tensor.size(2)))


def _expect_compatible_cache(actual: StageBLayerPathCache, expected: StageBLayerPathCache) -> None:
    for name, actual_tensor, expected_tensor in (
        ("key_states", actual.key_states, expected.key_states),
        ("value_states", actual.value_states, expected.value_states),
        ("attention_outputs", actual.attention_outputs, expected.attention_outputs),
        ("ffn_outputs", actual.ffn_outputs, expected.ffn_outputs),
        ("hidden_states", actual.hidden_states, expected.hidden_states),
        ("cache_age", actual.cache_age, expected.cache_age),
    ):
        _expect_shape(name, tuple(expected_tensor.shape), tuple(actual_tensor.shape))


def _expect_shape(name: str, expected: tuple[int, ...], actual: tuple[int, ...]) -> None:
    if actual != expected:
        raise RecordSchemaError(name, str(expected), str(actual))


def _expect_input_ids(input_ids: torch.Tensor) -> None:
    if input_ids.dim() != 1:
        raise RecordSchemaError("input_ids", "rank 1 [positions]", tuple(input_ids.shape))
    if input_ids.dtype == torch.bool or torch.is_floating_point(input_ids):
        raise RecordSchemaError("input_ids", "integer tensor", str(input_ids.dtype))


def _expect_positions_in_range(
    name: str,
    positions: tuple[int, ...],
    upper_bound: int,
) -> None:
    invalid = tuple(position for position in positions if position >= upper_bound)
    if invalid:
        raise RecordSchemaError(name, f"values in [0, {upper_bound})", str(invalid))


def _expect_unique_nonnegative(name: str, positions: tuple[int, ...]) -> None:
    for position in positions:
        _expect_nonnegative_int(name, position)
    if len(set(positions)) != len(positions):
        raise RecordSchemaError(name, "unique non-negative int tuple", str(positions))


def _expect_nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RecordSchemaError(name, "non-negative int", str(value))
