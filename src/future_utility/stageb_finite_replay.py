from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch

from . import stageb_refresh_payloads as payloads
from .stageb_partial_refresh import StageBLayerPathCache
from .stageb_refresh_positions import StageBRefreshCandidatePosition


@dataclass(frozen=True, slots=True)
class StageBFiniteReplayPayload:
    current_cache: StageBLayerPathCache
    dense_cache: StageBLayerPathCache
    logit_projection: torch.Tensor
    context_projection: torch.Tensor
    logit_bias: torch.Tensor

    def __post_init__(self) -> None:
        _expect_cache_shape(self.current_cache, self.dense_cache)
        _expect_replay_matrix("logit_projection", self.logit_projection, self.dense_cache.hidden_states.size(-1))
        _expect_replay_matrix("context_projection", self.context_projection, self.dense_cache.hidden_states.size(-1))
        payloads.expect_rank("logit_bias", self.logit_bias, 1)
        payloads.expect_float_tensor("logit_bias", self.logit_bias.unsqueeze(0))
        payloads.expect_shape("context_projection", tuple(self.logit_projection.shape), tuple(self.context_projection.shape))
        payloads.expect_shape("logit_bias vocab", (int(self.logit_projection.size(1)),), tuple(self.logit_bias.shape))


def finite_replay_payload_from_trace_state(
    input_ids: torch.Tensor,
    num_layers: int,
    candidates: tuple[StageBRefreshCandidatePosition, ...],
    cache_age: torch.Tensor,
    last_refresh_step: torch.Tensor,
) -> StageBFiniteReplayPayload:
    dense_cache = _dense_cache(input_ids, num_layers)
    current_hidden = dense_cache.hidden_states.clone()
    for candidate_idx, candidate in enumerate(candidates):
        age = cache_age[:, candidate_idx].to(dtype=current_hidden.dtype)
        step = last_refresh_step[:, candidate_idx].to(dtype=current_hidden.dtype)
        direction = -1.0 if candidate_idx % 2 == 0 else 1.0
        current_hidden[:, candidate.position, 1] += direction * age * (1.0 + step.remainder(3.0) * 0.1)
    vocab_axis = torch.arange(max(int(input_ids.max().item()) + 1, 16), dtype=torch.float32)
    return StageBFiniteReplayPayload(
        current_cache=replace(dense_cache, hidden_states=current_hidden, cache_age=_sequence_cache_age(input_ids, candidates, cache_age)),
        dense_cache=dense_cache,
        logit_projection=torch.stack((torch.sin(vocab_axis * 0.17) * 0.12, torch.cos(vocab_axis * 0.11) * 0.08)),
        context_projection=torch.stack((torch.cos(vocab_axis * 0.07) * 0.04, torch.sin(vocab_axis * 0.13) * 0.18)),
        logit_bias=torch.zeros((vocab_axis.numel(),), dtype=torch.float32),
    )


def finite_replay_to_payload(payload: StageBFiniteReplayPayload) -> dict[str, payloads.StageBPayloadValue]:
    return {
        "finite_current_key_states": payload.current_cache.key_states.detach().cpu(),
        "finite_current_value_states": payload.current_cache.value_states.detach().cpu(),
        "finite_current_attention_outputs": payload.current_cache.attention_outputs.detach().cpu(),
        "finite_current_ffn_outputs": payload.current_cache.ffn_outputs.detach().cpu(),
        "finite_current_hidden_states": payload.current_cache.hidden_states.detach().cpu(),
        "finite_current_cache_age": payload.current_cache.cache_age.detach().cpu(),
        "finite_dense_key_states": payload.dense_cache.key_states.detach().cpu(),
        "finite_dense_value_states": payload.dense_cache.value_states.detach().cpu(),
        "finite_dense_attention_outputs": payload.dense_cache.attention_outputs.detach().cpu(),
        "finite_dense_ffn_outputs": payload.dense_cache.ffn_outputs.detach().cpu(),
        "finite_dense_hidden_states": payload.dense_cache.hidden_states.detach().cpu(),
        "finite_dense_cache_age": payload.dense_cache.cache_age.detach().cpu(),
        "finite_logit_projection": payload.logit_projection.detach().cpu(),
        "finite_context_projection": payload.context_projection.detach().cpu(),
        "finite_logit_bias": payload.logit_bias.detach().cpu(),
    }


def finite_replay_from_payload(payload: Mapping[str, payloads.StageBPayloadValue]) -> StageBFiniteReplayPayload | None:
    if "finite_current_hidden_states" not in payload:
        return None
    return StageBFiniteReplayPayload(
        current_cache=_cache_from_payload(payload, "finite_current"),
        dense_cache=_cache_from_payload(payload, "finite_dense"),
        logit_projection=payloads.tensor_value(payload, "finite_logit_projection"),
        context_projection=payloads.tensor_value(payload, "finite_context_projection"),
        logit_bias=payloads.tensor_value(payload, "finite_logit_bias"),
    )


def _dense_cache(input_ids: torch.Tensor, num_layers: int) -> StageBLayerPathCache:
    tokens = input_ids.to(dtype=torch.float32)
    positions = torch.arange(input_ids.numel(), dtype=torch.float32)
    base_hidden = torch.stack((tokens * 0.05 + positions, tokens * 0.1 - positions), dim=-1)
    components = tuple(torch.stack(tuple(base_hidden + float(layer + offset) for layer in range(num_layers))) for offset in (1, 3, 5, 7, 9))
    return StageBLayerPathCache(*components, torch.zeros((num_layers, input_ids.numel()), dtype=torch.long))


def _sequence_cache_age(
    input_ids: torch.Tensor,
    candidates: tuple[StageBRefreshCandidatePosition, ...],
    cache_age: torch.Tensor,
) -> torch.Tensor:
    full_age = torch.ones((cache_age.size(0), int(input_ids.numel())), dtype=cache_age.dtype)
    for candidate_idx, candidate in enumerate(candidates):
        full_age[:, candidate.position] = cache_age[:, candidate_idx]
    return full_age


def _cache_from_payload(payload: Mapping[str, payloads.StageBPayloadValue], prefix: str) -> StageBLayerPathCache:
    return StageBLayerPathCache(
        key_states=payloads.tensor_value(payload, f"{prefix}_key_states"),
        value_states=payloads.tensor_value(payload, f"{prefix}_value_states"),
        attention_outputs=payloads.tensor_value(payload, f"{prefix}_attention_outputs"),
        ffn_outputs=payloads.tensor_value(payload, f"{prefix}_ffn_outputs"),
        hidden_states=payloads.tensor_value(payload, f"{prefix}_hidden_states"),
        cache_age=payloads.tensor_value(payload, f"{prefix}_cache_age"),
    )


def _expect_cache_shape(actual: StageBLayerPathCache, expected: StageBLayerPathCache) -> None:
    for name, actual_tensor, expected_tensor in (
        ("key_states", actual.key_states, expected.key_states),
        ("value_states", actual.value_states, expected.value_states),
        ("attention_outputs", actual.attention_outputs, expected.attention_outputs),
        ("ffn_outputs", actual.ffn_outputs, expected.ffn_outputs),
        ("hidden_states", actual.hidden_states, expected.hidden_states),
        ("cache_age", actual.cache_age, expected.cache_age),
    ):
        payloads.expect_shape(name, tuple(expected_tensor.shape), tuple(actual_tensor.shape))


def _expect_replay_matrix(name: str, tensor: torch.Tensor, hidden_width: int) -> None:
    payloads.expect_rank(name, tensor, 2)
    payloads.expect_float_tensor(name, tensor)
    payloads.expect_shape(f"{name} hidden width", (hidden_width,), (int(tensor.size(0)),))
