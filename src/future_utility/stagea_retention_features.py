from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import torch

from src.frame import Frame

from .records import ArtifactValue, JsonValue, RecordSchemaError, load_artifact_payload
from .stageb_refresh_contracts import StageBMixedCacheState
from .stageb_refresh_payloads import pt_path

STAGEA_RETENTION_FEATURE_SCHEMA: Final = "stagea_retention_features_v2"
FEATURE_CONTRACT: Final = ("reader_importance", "reader_importance_delta", "frontier_distance", "cache_age")


@dataclass(frozen=True, slots=True)
class StageARetentionFeatures:
    values: torch.Tensor
    layer_indices: torch.Tensor
    candidate_positions: torch.Tensor
    source_metadata: Mapping[str, JsonValue] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StageARetentionFeatureBatch:
    features: StageARetentionFeatures
    utility_raw: torch.Tensor
    observed_mask: torch.Tensor
    label_provenance: Mapping[str, JsonValue]


def build_runtime_stagea_retention_features(
    frame: Frame,
    block_mask: torch.Tensor,
    cache_state: StageBMixedCacheState,
) -> StageARetentionFeatures:
    positions, response_positions, frontier, decision_step = _runtime_rows(frame, block_mask)
    age = cache_state.cache_age
    candidates = torch.tensor(positions, dtype=torch.long, device=age.device)
    response_index = torch.tensor(response_positions, dtype=torch.long, device=age.device)
    layers = torch.arange(age.size(0), dtype=torch.long, device=age.device)
    cache_age = _select_cache_values("cache_age", age, response_index)
    distance = torch.tensor(frontier, dtype=torch.float32, device=age.device)
    reader_importance = cache_age.to(dtype=torch.float32)
    reader_delta = _cache_values_or_zero(cache_state, response_index, reader_importance)
    values = torch.stack(
        (
            reader_importance,
            reader_delta,
            distance.unsqueeze(0).expand_as(reader_importance),
            cache_age.to(dtype=torch.float32),
        ),
        dim=-1,
    )
    features = StageARetentionFeatures(
        values=values.to(dtype=torch.float32),
        layer_indices=layers,
        candidate_positions=candidates,
        source_metadata={
            "reader_importance_source": "cache_age",
            "reader_importance_delta_source": "last_refresh_step_delta",
            "frontier_distance_source": "active_block_distance",
            "cache_age_source": "cache_state.cache_age",
            "decision_step": int(decision_step),
        },
    )
    validate_stagea_retention_features(features)
    return features


def load_stagea_retention_feature_batches(root: str | Path) -> tuple[StageARetentionFeatureBatch, ...]:
    batches = tuple(_batch_from_payload(load_artifact_payload(path)) for path in _pt_paths(Path(root)))
    if not batches:
        raise RecordSchemaError("retention features", "at least one .pt artifact", "empty")
    return batches


def validate_stagea_retention_features(features: StageARetentionFeatures) -> None:
    if features.values.dim() != 3 or features.values.size(-1) != len(FEATURE_CONTRACT):
        raise RecordSchemaError("retention_feature_values", f"rank 3 [..., {len(FEATURE_CONTRACT)}]", tuple(features.values.shape))
    if features.values.dtype != torch.float32 or not bool(torch.isfinite(features.values).all()):
        raise RecordSchemaError("retention_feature_values", "finite torch.float32", str(features.values.dtype))
    if features.layer_indices.shape != (features.values.size(0),) or features.layer_indices.dtype != torch.long:
        raise RecordSchemaError("retention_feature_layer_indices", f"torch.int64 shape {(features.values.size(0),)}", tuple(features.layer_indices.shape))
    _expect_candidate_positions(features.candidate_positions, features.values.size(1))
    _expect_metadata("retention_feature_source_metadata", features.source_metadata)


def _batch_from_payload(payload: Mapping[str, ArtifactValue]) -> StageARetentionFeatureBatch:
    schema = payload.get("retention_feature_schema")
    if schema != STAGEA_RETENTION_FEATURE_SCHEMA:
        raise RecordSchemaError("retention_feature_schema", STAGEA_RETENTION_FEATURE_SCHEMA, str(schema))
    values = _tensor(payload, "retention_feature_values")
    features = StageARetentionFeatures(
        values=values.to(dtype=torch.float32),
        layer_indices=_tensor(payload, "retention_feature_layer_indices").to(dtype=torch.long),
        candidate_positions=_tensor(payload, "candidate_positions").to(dtype=torch.long),
        source_metadata=_metadata(payload, "retention_feature_source_metadata"),
    )
    validate_stagea_retention_features(features)
    utility_raw = _tensor(payload, "utility_raw").to(dtype=torch.float32)
    observed_mask = _tensor(payload, "observed_mask").to(dtype=torch.bool)
    if tuple(utility_raw.shape) != tuple(features.values.shape[:2]):
        raise RecordSchemaError("utility_raw", str(tuple(features.values.shape[:2])), tuple(utility_raw.shape))
    if tuple(observed_mask.shape) != tuple(features.values.shape[:2]):
        raise RecordSchemaError("observed_mask", str(tuple(features.values.shape[:2])), tuple(observed_mask.shape))
    return StageARetentionFeatureBatch(
        features=features,
        utility_raw=utility_raw,
        observed_mask=observed_mask,
        label_provenance=_metadata(payload, "retention_label_provenance"),
    )


def _runtime_rows(frame: Frame, block_mask: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...], int]:
    generated = frame.generated_tokens
    response_len = int(generated.size(-1))
    prompt_len = int(frame.prompts.size(-1))
    active_offsets = tuple(int(index) for index in torch.nonzero(block_mask[0].to(dtype=torch.bool), as_tuple=True)[0].tolist())
    positions = tuple(prompt_len + index for index in range(response_len) if index not in active_offsets)
    response_positions = tuple(position - prompt_len for position in positions)
    active_positions = tuple(prompt_len + index for index in active_offsets)
    seq_len = max(prompt_len + response_len, 1)
    frontier = tuple(_normalized_frontier_distance(position, active_positions, seq_len) for position in positions)
    return positions, response_positions, frontier, int(frame.steps.max().item())


def _select_cache_values(name: str, values: torch.Tensor, response_index: torch.Tensor) -> torch.Tensor:
    if values.dim() != 2:
        raise RecordSchemaError(name, "rank 2 [layers, response]", tuple(values.shape))
    return values.index_select(1, response_index.to(device=values.device, dtype=torch.long))


def _cache_values_or_zero(
    cache_state: StageBMixedCacheState,
    response_index: torch.Tensor,
    fallback: torch.Tensor,
) -> torch.Tensor:
    values = cache_state.last_refresh_step
    if tuple(values.shape) != tuple(cache_state.cache_age.shape):
        return torch.zeros_like(fallback)
    selected = values.index_select(1, response_index.to(device=values.device, dtype=torch.long))
    return selected.to(dtype=torch.float32)


def _expect_metadata(name: str, metadata: Mapping[str, JsonValue]) -> None:
    valid = all(isinstance(key, str) and isinstance(value, bool | float | int | str) for key, value in metadata.items())
    if not valid:
        raise RecordSchemaError(name, "JSON-scalar metadata mapping", "non-json")


def _expect_candidate_positions(values: torch.Tensor, candidates: int) -> None:
    if values.shape != (candidates,) or values.dtype != torch.long:
        raise RecordSchemaError("candidate_positions", f"torch.int64 shape {(candidates,)}", tuple(values.shape))
    if values.numel() == 0:
        return
    if not bool(torch.all(values[1:] > values[:-1])):
        raise RecordSchemaError("candidate_positions", "unique sorted absolute token positions", tuple(values.tolist()))


def _tensor(payload: Mapping[str, ArtifactValue], key: str) -> torch.Tensor:
    value = payload.get(key)
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value


def _metadata(payload: Mapping[str, ArtifactValue], key: str) -> Mapping[str, JsonValue]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise RecordSchemaError(key, "metadata dict", type(value).__name__)
    return value


def _normalized_frontier_distance(candidate_position: int, active_positions: tuple[int, ...], seq_len: int) -> float:
    if not active_positions:
        return 1.0
    return min(abs(candidate_position - active) for active in active_positions) / float(seq_len)


def _pt_paths(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        return (pt_path(path),)
    if not path.exists():
        raise RecordSchemaError("retention features", "existing file or directory", str(path))
    return tuple(sorted(pt_path(item) for item in path.rglob("*.pt")))
