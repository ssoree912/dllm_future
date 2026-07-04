from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import sys
from typing import TypeVar

import torch

from .records import RecordSchemaError

TTarget = TypeVar("TTarget")
sys.modules.setdefault("future_utility.oracle_capture", sys.modules[__name__])
sys.modules.setdefault("src.future_utility.oracle_capture", sys.modules[__name__])
_ACTIVE_CAPTURE: ContextVar[OracleCapture | None] = ContextVar("future_utility_oracle_capture", default=None)


@dataclass(frozen=True, slots=True)
class OracleCaptureConfig:
    capture_attention: bool = False
    retain_grad: bool = False
    layer_indices: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class PostCacheKVSnapshot:
    layer_idx: int
    key_states: torch.Tensor
    value_states: torch.Tensor
    cache_positions: torch.Tensor


@dataclass(frozen=True, slots=True)
class AttentionSnapshot:
    layer_idx: int
    attention_weights: torch.Tensor


@dataclass(slots=True)
class OracleCapture:
    config: OracleCaptureConfig
    post_cache_kv: dict[int, list[PostCacheKVSnapshot]] = field(default_factory=dict)
    attention: dict[int, list[AttentionSnapshot]] = field(default_factory=dict)

    def record_post_cache_kv(
        self,
        *,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_positions: torch.Tensor,
    ) -> None:
        _expect_rank("key_states", key_states, 4)
        _expect_rank("value_states", value_states, 4)
        _expect_rank("cache_positions", cache_positions, 1)
        if key_states.shape != value_states.shape:
            raise RecordSchemaError("value_states", str(tuple(key_states.shape)), tuple(value_states.shape))
        if cache_positions.numel() != key_states.size(2):
            raise RecordSchemaError("cache_positions", str(key_states.size(2)), str(cache_positions.numel()))
        snapshot = PostCacheKVSnapshot(
            layer_idx=layer_idx,
            key_states=_capture_tensor(key_states, retain_grad=self.config.retain_grad),
            value_states=_capture_tensor(value_states, retain_grad=self.config.retain_grad),
            cache_positions=cache_positions.detach().cpu().clone(),
        )
        self.post_cache_kv.setdefault(layer_idx, []).append(snapshot)

    def latest_post_cache_kv(self, *, layer_idx: int) -> PostCacheKVSnapshot:
        snapshots = self.post_cache_kv.get(layer_idx)
        if not snapshots:
            raise RecordSchemaError("post_cache_kv", f"layer {layer_idx} snapshot", "missing")
        return snapshots[-1]

    def record_attention(self, *, layer_idx: int, attention_weights: torch.Tensor) -> None:
        _expect_rank("attention_weights", attention_weights, 4)
        snapshot = AttentionSnapshot(
            layer_idx=layer_idx,
            attention_weights=_capture_tensor(attention_weights, retain_grad=False),
        )
        self.attention.setdefault(layer_idx, []).append(snapshot)

    def latest_attention(self, *, layer_idx: int) -> AttentionSnapshot:
        snapshots = self.attention.get(layer_idx)
        if not snapshots:
            raise RecordSchemaError("attention", f"layer {layer_idx} snapshot", "missing")
        return snapshots[-1]


@contextmanager
def oracle_capture_context(capture: OracleCapture) -> Iterator[OracleCapture]:
    token = _ACTIVE_CAPTURE.set(capture)
    try:
        yield capture
    finally:
        _ACTIVE_CAPTURE.reset(token)


def active_oracle_capture() -> OracleCapture | None:
    return _ACTIVE_CAPTURE.get()


def record_llada_post_cache_kv(
    *,
    layer_idx: int,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    cache_positions: torch.Tensor | None,
) -> None:
    capture = active_oracle_capture()
    if capture is None or not _captures_layer(capture.config, layer_idx):
        return
    capture.record_post_cache_kv(
        layer_idx=layer_idx,
        key_states=key_states,
        value_states=value_states,
        cache_positions=_resolved_cache_positions(key_states, cache_positions),
    )


def record_llada_attention_weights(
    *,
    layer_idx: int,
    attention_weights: torch.Tensor | None,
) -> None:
    capture = active_oracle_capture()
    if capture is None or not capture.config.capture_attention or not _captures_layer(capture.config, layer_idx):
        return
    if attention_weights is None:
        raise RecordSchemaError("attention_weights", "eager attention weights", "missing")
    capture.record_attention(layer_idx=layer_idx, attention_weights=attention_weights)


@contextmanager
def method_patch(
    target: TTarget,
    method_name: str,
    replacement: Callable[..., str],
) -> Iterator[None]:
    original = getattr(target, method_name)
    setattr(target, method_name, replacement)
    try:
        yield
    finally:
        setattr(target, method_name, original)


def _capture_tensor(tensor: torch.Tensor, *, retain_grad: bool) -> torch.Tensor:
    if retain_grad:
        if tensor.requires_grad:
            tensor.retain_grad()
        return tensor
    return tensor.detach().cpu().clone()


def _captures_layer(config: OracleCaptureConfig, layer_idx: int) -> bool:
    if config.layer_indices is None:
        return True
    return layer_idx in config.layer_indices


def _resolved_cache_positions(
    key_states: torch.Tensor,
    cache_positions: torch.Tensor | None,
) -> torch.Tensor:
    seq_len = key_states.size(2)
    if cache_positions is None:
        return torch.arange(seq_len, dtype=torch.long, device=key_states.device)
    positions = cache_positions.reshape(-1)
    if positions.numel() == seq_len:
        return positions.to(device=key_states.device, dtype=torch.long)
    return torch.arange(seq_len, dtype=torch.long, device=key_states.device)


def _expect_rank(name: str, tensor: torch.Tensor, rank: int) -> None:
    if tensor.dim() != rank:
        raise RecordSchemaError(name, f"rank {rank}", tuple(tensor.shape))
