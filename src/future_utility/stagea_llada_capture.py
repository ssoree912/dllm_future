from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import torch

from .oracle_capture import AttentionSnapshot, OracleCapture, PostCacheKVSnapshot
from .records import RecordSchemaError


class StageALLaDAAttentionPayload(TypedDict):
    decision_attention_query_positions: torch.Tensor
    decision_attention_weights: torch.Tensor
    horizon_attention_query_positions: torch.Tensor
    horizon_attention_weights: torch.Tensor
    value_norms: torch.Tensor


@dataclass(frozen=True, slots=True)
class StageALLaDAAttentionPayloadRequest:
    layer_indices: tuple[int, ...]
    decision_query_positions: torch.Tensor
    horizon_query_positions: torch.Tensor
    decision_snapshot_index: int = 0
    horizon_snapshot_index: int = -1


@dataclass(frozen=True, slots=True)
class _AttentionSnapshotSelection:
    layer_idx: int
    snapshot_index: int
    name: str


def build_stagea_llada_attention_payload(
    capture: OracleCapture,
    request: StageALLaDAAttentionPayloadRequest,
) -> StageALLaDAAttentionPayload:
    layer_indices = _layer_indices(request.layer_indices)
    decision_positions = _query_positions(
        "decision_attention_query_positions",
        request.decision_query_positions,
    )
    horizon_positions = _query_positions(
        "horizon_attention_query_positions",
        request.horizon_query_positions,
    )
    decision_layers: list[torch.Tensor] = []
    horizon_layers: list[torch.Tensor] = []
    value_layers: list[torch.Tensor] = []
    expected_seq_len: int | None = None

    for layer_idx in layer_indices:
        decision = _attention_rows(
            _attention_snapshot(
                capture,
                _AttentionSnapshotSelection(
                    layer_idx=layer_idx,
                    snapshot_index=request.decision_snapshot_index,
                    name="decision_attention_weights",
                ),
            ),
            positions=decision_positions,
            name="decision_attention_weights",
        )
        horizon = _attention_rows(
            _attention_snapshot(
                capture,
                _AttentionSnapshotSelection(
                    layer_idx=layer_idx,
                    snapshot_index=request.horizon_snapshot_index,
                    name="horizon_attention_weights",
                ),
            ),
            positions=horizon_positions,
            name="horizon_attention_weights",
        )
        layer_seq_len = _consistent_seq_len(
            expected_seq_len,
            decision=decision,
            horizon=horizon,
        )
        expected_seq_len = layer_seq_len
        values = _value_norms_for_layer(
            capture.latest_post_cache_kv(layer_idx=layer_idx),
            seq_len=layer_seq_len,
        )
        decision_layers.append(decision)
        horizon_layers.append(horizon)
        value_layers.append(values)

    return {
        "decision_attention_query_positions": decision_positions,
        "decision_attention_weights": torch.stack(decision_layers),
        "horizon_attention_query_positions": horizon_positions,
        "horizon_attention_weights": torch.stack(horizon_layers),
        "value_norms": torch.stack(value_layers),
    }


def _layer_indices(layer_indices: tuple[int, ...]) -> tuple[int, ...]:
    if not layer_indices:
        raise RecordSchemaError("layer_indices", "non-empty tuple[int, ...]", "empty")
    return layer_indices


def _query_positions(name: str, positions: torch.Tensor) -> torch.Tensor:
    if positions.dim() != 1:
        raise RecordSchemaError(name, "rank 1 query positions", tuple(positions.shape))
    if positions.numel() == 0:
        raise RecordSchemaError(name, "at least one query position", "empty")
    if positions.dtype == torch.bool or torch.is_floating_point(positions) or torch.is_complex(positions):
        raise RecordSchemaError(name, "integer tensor", str(positions.dtype))
    resolved = positions.detach().cpu().to(dtype=torch.long).clone()
    if bool(torch.any(resolved < 0)):
        raise RecordSchemaError(name, "non-negative query positions", tuple(int(value) for value in resolved.tolist()))
    return resolved


def _attention_snapshot(
    capture: OracleCapture,
    selection: _AttentionSnapshotSelection,
) -> AttentionSnapshot:
    snapshots = capture.attention.get(selection.layer_idx)
    if not snapshots:
        raise RecordSchemaError(selection.name, f"layer {selection.layer_idx} attention snapshot", "missing")
    try:
        return snapshots[selection.snapshot_index]
    except IndexError as exc:
        raise RecordSchemaError(
            selection.name,
            f"layer {selection.layer_idx} attention snapshot index {selection.snapshot_index}",
            f"{len(snapshots)} snapshots",
        ) from exc


def _attention_rows(snapshot: AttentionSnapshot, *, positions: torch.Tensor, name: str) -> torch.Tensor:
    weights = snapshot.attention_weights
    if weights.dim() != 4:
        raise RecordSchemaError(name, "rank 4 [batch, heads, query, key]", tuple(weights.shape))
    if weights.size(0) != 1:
        raise RecordSchemaError(name, "batch size 1", str(int(weights.size(0))))
    if weights.size(3) == 0:
        raise RecordSchemaError(name, "non-empty key sequence", "empty")
    max_position = int(torch.max(positions).item())
    if weights.size(2) <= max_position:
        raise RecordSchemaError(
            name,
            f"full-sequence query rows through absolute position {max_position}",
            str(int(weights.size(2))),
        )
    resolved = weights.detach().cpu().to(dtype=torch.float32)
    return resolved[0, :, positions, :].mean(dim=0).clone()


def _consistent_seq_len(
    expected_seq_len: int | None,
    *,
    decision: torch.Tensor,
    horizon: torch.Tensor,
) -> int:
    decision_seq_len = int(decision.size(1))
    horizon_seq_len = int(horizon.size(1))
    if decision_seq_len != horizon_seq_len:
        raise RecordSchemaError("horizon_attention_weights", f"seq {decision_seq_len}", str(horizon_seq_len))
    if expected_seq_len is not None and expected_seq_len != decision_seq_len:
        raise RecordSchemaError("decision_attention_weights", f"seq {expected_seq_len}", str(decision_seq_len))
    return decision_seq_len


def _value_norms_for_layer(snapshot: PostCacheKVSnapshot, *, seq_len: int) -> torch.Tensor:
    value_states = snapshot.value_states
    if value_states.dim() != 4:
        raise RecordSchemaError("value_states", "rank 4 [batch, kv_heads, seq, head_dim]", tuple(value_states.shape))
    if value_states.size(0) != 1:
        raise RecordSchemaError("value_states", "batch size 1", str(int(value_states.size(0))))
    positions = _cache_positions(snapshot.cache_positions, seq_len=seq_len, value_seq_len=int(value_states.size(2)))
    values = value_states.detach().cpu().to(dtype=torch.float32)[0].transpose(0, 1).reshape(seq_len, -1)
    norms = torch.linalg.vector_norm(values, dim=1)
    ordered = torch.empty((seq_len,), dtype=torch.float32)
    ordered.index_copy_(0, positions, norms)
    return ordered


def _cache_positions(positions: torch.Tensor, *, seq_len: int, value_seq_len: int) -> torch.Tensor:
    if positions.dim() != 1:
        raise RecordSchemaError("cache_positions", "rank 1", tuple(positions.shape))
    if positions.dtype == torch.bool or torch.is_floating_point(positions) or torch.is_complex(positions):
        raise RecordSchemaError("cache_positions", "integer tensor", str(positions.dtype))
    if positions.numel() != value_seq_len:
        raise RecordSchemaError("cache_positions", f"{value_seq_len} positions", str(int(positions.numel())))
    if positions.numel() != seq_len:
        raise RecordSchemaError("value_norms", f"{seq_len} cached values", str(int(positions.numel())))
    resolved = positions.detach().cpu().to(dtype=torch.long).clone()
    if bool(torch.any((resolved < 0) | (resolved >= seq_len))):
        raise RecordSchemaError("cache_positions", f"values in [0, {seq_len})", tuple(positions.shape))
    if int(torch.unique(resolved).numel()) != seq_len:
        raise RecordSchemaError("cache_positions", "unique full sequence positions", tuple(positions.shape))
    return resolved
