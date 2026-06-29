from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TypeAlias

import torch

from src.frame import Frame

from .records import ArtifactValue, JsonValue, RecordSchemaError, load_artifact_payload
from .stagea_candidates import StageAFrameState, build_stagea_decision
from .stagea_records import StageATeacherLabelArtifact
from .stagea_retention_labels import STAGEA_RETENTION_LABEL_SCHEMA
from .stageb_refresh_contracts import StageBMixedCacheState
from .stageb_refresh_payloads import pt_path

STAGEA_RETENTION_FEATURE_SCHEMA: Final = "stagea_retention_features_v1"
FEATURE_CONTRACT: Final = ("importance_proxy", "importance_variance_proxy", "importance_slope_proxy", "frontier_distance", "cache_age", "last_refresh_step", "absolute_position", "block_index")
RetentionPayloadValue: TypeAlias = ArtifactValue | tuple[str, ...]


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
    frame: StageAFrameState | Frame,
    block_mask: torch.Tensor,
    cache_state: StageBMixedCacheState,
) -> StageARetentionFeatures:
    positions, response_positions, frontier, absolute_position, block_index, decision_step = _runtime_rows(frame, block_mask)
    cache_age = getattr(cache_state, "cache_age", None)
    if cache_age is not None and not isinstance(cache_age, torch.Tensor):
        raise RecordSchemaError("cache_age", "torch.Tensor", type(cache_age).__name__)
    layout = cache_age if cache_age is not None else next((value for name in ("last_refresh_step", "token_importance_ema", "importance_variance_ema", "token_importance_variance_ema", "token_importance_ema_variance", "importance_slope_ema", "token_importance_slope_ema", "token_importance_ema_delta") if isinstance((value := getattr(cache_state, name, None)), torch.Tensor)), block_mask.reshape(1, -1))
    candidates = torch.tensor(positions, dtype=torch.long, device=layout.device)
    response_index = torch.tensor(response_positions, dtype=torch.long, device=layout.device)
    layers = torch.arange(layout.size(0), dtype=torch.long, device=layout.device)
    age = _select_cache_values("cache_age", cache_age, candidates, response_index) if cache_age is not None else (layers.to(dtype=torch.float32) + float(decision_step + 1)).unsqueeze(1).expand(layers.numel(), candidates.numel())
    age_source = "cache_state.cache_age" if cache_age is not None else "synthetic_decision_step"
    refresh_values = _cache_values_from(cache_state, ("last_refresh_step",), candidates, response_index)
    refresh = torch.zeros_like(age, dtype=torch.float32) if refresh_values is None else refresh_values[0].to(dtype=torch.float32)
    refresh_source = "unavailable_zero_normalized_by_decision_step" if refresh_values is None else f"{refresh_values[1]}_normalized_by_decision_step"
    distance = torch.tensor(frontier, dtype=torch.float32, device=layout.device)
    absolute = torch.tensor(absolute_position, dtype=torch.float32, device=layout.device)
    proxy, proxy_source = _importance_proxy(cache_state, candidates, response_index, age.to(dtype=torch.float32), distance, absolute)
    variance, variance_source = _cache_values_or_zero(cache_state, ("importance_variance_ema", "token_importance_variance_ema", "token_importance_ema_variance"), candidates, response_index, proxy)
    slope, slope_source = _cache_values_or_zero(cache_state, ("importance_slope_ema", "token_importance_slope_ema", "token_importance_ema_delta"), candidates, response_index, proxy)
    values = torch.stack((proxy, variance, slope, distance.unsqueeze(0).expand_as(proxy), age.to(dtype=torch.float32), refresh / float(decision_step + 1), absolute.unsqueeze(0).expand_as(proxy), torch.full_like(proxy, float(block_index))), dim=-1)
    features = StageARetentionFeatures(
        values=values.to(dtype=torch.float32),
        layer_indices=layers,
        candidate_positions=candidates,
        source_metadata={"importance_proxy_source": proxy_source, "importance_variance_source": variance_source, "importance_slope_source": slope_source, "frontier_distance_source": "protected_active_positions_normalized_by_seq_len", "cache_age_source": age_source, "last_refresh_step_source": refresh_source, "absolute_position_source": "candidate_position_normalized_by_seq_len"},
    )
    validate_stagea_retention_features(features)
    return features


def build_stagea_retention_features(
    label_artifact: StageATeacherLabelArtifact,
    runtime_feature_state: StageARetentionFeatures,
) -> StageARetentionFeatureBatch:
    _expect_retention_label(label_artifact)
    expected_positions = torch.tensor(tuple(item.position for item in label_artifact.candidate_positions), dtype=torch.long)
    expected_layers = torch.tensor(label_artifact.layer_indices, dtype=torch.long)
    validate_stagea_retention_features(runtime_feature_state)
    _expect_tensor_equal("candidate_positions", expected_positions, runtime_feature_state.candidate_positions.cpu())
    _expect_tensor_equal("layer_indices", expected_layers, runtime_feature_state.layer_indices.cpu())
    _expect_training_targets(label_artifact.utility_raw, label_artifact.observed_mask, runtime_feature_state)
    return StageARetentionFeatureBatch(
        features=runtime_feature_state,
        utility_raw=label_artifact.utility_raw.to(dtype=torch.float32),
        observed_mask=label_artifact.observed_mask,
        label_provenance=_label_provenance(label_artifact),
    )


def save_stagea_retention_feature_artifact(
    label_artifact: StageATeacherLabelArtifact,
    path: str | Path,
    *,
    runtime_feature_state: StageARetentionFeatures,
) -> None:
    batch = build_stagea_retention_features(label_artifact, runtime_feature_state)
    payload: dict[str, RetentionPayloadValue] = {
        "retention_feature_schema": STAGEA_RETENTION_FEATURE_SCHEMA, "retention_feature_contract": FEATURE_CONTRACT, "retention_feature_values": batch.features.values.detach().cpu(), "retention_feature_layer_indices": batch.features.layer_indices.detach().cpu(),
        "candidate_positions": batch.features.candidate_positions.detach().cpu(), "retention_feature_source_metadata": dict(batch.features.source_metadata), "utility_raw": batch.utility_raw.detach().cpu(), "observed_mask": batch.observed_mask.detach().cpu(), "retention_label_provenance": dict(batch.label_provenance),
    }
    output_path = pt_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)


def build_retention_features_from_stageb_record(record: object) -> StageARetentionFeatureBatch:
    """Build a retention feature batch from a StageBRefreshDecisionArtifact.

    Uses ``utility_raw`` from the Stage-B record as the importance proxy so that
    offline training features match what ``_build_retention_features_from_artifact``
    computes at scheduler inference time.
    """
    utility = record.utility_raw.to(dtype=torch.float32)  # type: ignore[union-attr]
    n_layers, n_cands = utility.shape
    candidates = torch.tensor([c.position for c in record.candidate_positions], dtype=torch.long)  # type: ignore[union-attr]
    layers = torch.tensor(list(record.layer_indices), dtype=torch.long)  # type: ignore[union-attr]
    seq_len = float(max(candidates.max().item() + 1, record.prompt_len + n_cands))  # type: ignore[union-attr]

    active = list(record.active_query_positions) if record.active_query_positions else [int(candidates.max().item())]  # type: ignore[union-attr]
    frontier = torch.tensor(
        [min(abs(int(c) - a) for a in active) / seq_len for c in candidates.tolist()],
        dtype=torch.float32,
    )
    absolute = candidates.to(dtype=torch.float32) / seq_len

    variance = utility.var(dim=0, unbiased=False).unsqueeze(0).expand(n_layers, -1)
    ly = layers.to(dtype=torch.float32)
    denom = ((ly - ly.mean()) ** 2).sum().clamp(min=1e-8)
    slope_1d = ((ly - ly.mean()).unsqueeze(1) * (utility - utility.mean(0))).sum(0) / denom
    slope = slope_1d.unsqueeze(0).expand(n_layers, -1)

    decision_step = int(record.decision_step)  # type: ignore[union-attr]
    age = (layers.to(dtype=torch.float32) + float(decision_step + 1)).unsqueeze(1).expand(n_layers, n_cands)
    refresh = torch.zeros_like(age)

    values = torch.stack([
        utility,
        variance,
        slope,
        frontier.unsqueeze(0).expand(n_layers, -1),
        age,
        refresh / float(decision_step + 1),
        absolute.unsqueeze(0).expand(n_layers, -1),
        torch.full((n_layers, n_cands), float(record.block_index)),  # type: ignore[union-attr]
    ], dim=-1)

    features = StageARetentionFeatures(
        values=values.to(dtype=torch.float32),
        layer_indices=layers,
        candidate_positions=candidates,
        source_metadata={"source": "stageb_trace_utility_raw", "dataset_name": str(record.dataset_name)},  # type: ignore[union-attr]
    )
    validate_stagea_retention_features(features)

    observed = record.observed_mask.to(dtype=torch.bool) if record.observed_mask is not None else torch.ones(n_layers, n_cands, dtype=torch.bool)  # type: ignore[union-attr]
    return StageARetentionFeatureBatch(
        features=features,
        utility_raw=utility,
        observed_mask=observed,
        label_provenance={"source": "stageb_trace", "sample_id": str(record.sample_id), "block_index": int(record.block_index)},  # type: ignore[union-attr]
    )


def build_retention_features_from_stagea_record(label: StageATeacherLabelArtifact) -> StageARetentionFeatureBatch:
    """Build a retention feature batch from a StageATeacherLabelArtifact (e.g. from LLaDA trace).

    Uses ``utility_raw`` as importance proxy so offline training features match
    ``_build_retention_features_from_artifact`` at scheduler inference time.
    """
    utility = label.utility_raw.to(dtype=torch.float32)  # [L, C]
    n_layers, n_cands = utility.shape
    candidates = torch.tensor([c.position for c in label.candidate_positions], dtype=torch.long)
    layers = torch.tensor(list(label.layer_indices), dtype=torch.long)
    seq_len = float(label.input_ids.numel())

    active = label.protected_active_positions.tolist() if label.protected_active_positions.numel() > 0 else [int(candidates.max().item())]
    frontier = torch.tensor(
        [min(abs(int(c) - int(a)) for a in active) / seq_len for c in candidates.tolist()],
        dtype=torch.float32,
    )
    absolute = candidates.to(dtype=torch.float32) / seq_len

    variance = utility.var(dim=0, unbiased=False).unsqueeze(0).expand(n_layers, -1)
    ly = layers.to(dtype=torch.float32)
    denom = ((ly - ly.mean()) ** 2).sum().clamp(min=1e-8)
    slope_1d = ((ly - ly.mean()).unsqueeze(1) * (utility - utility.mean(0))).sum(0) / denom
    slope = slope_1d.unsqueeze(0).expand(n_layers, -1)

    decision_step = int(label.decision_step)
    age = (layers.to(dtype=torch.float32) + float(decision_step + 1)).unsqueeze(1).expand(n_layers, n_cands)
    refresh = torch.zeros_like(age)

    values = torch.stack([
        utility,
        variance,
        slope,
        frontier.unsqueeze(0).expand(n_layers, -1),
        age,
        refresh / float(decision_step + 1),
        absolute.unsqueeze(0).expand(n_layers, -1),
        torch.full((n_layers, n_cands), float(label.block_index)),
    ], dim=-1)

    features = StageARetentionFeatures(
        values=values.to(dtype=torch.float32),
        layer_indices=layers,
        candidate_positions=candidates,
        source_metadata={"source": "stagea_llada_trace_utility_raw", "teacher_name": str(label.teacher_name)},
    )
    validate_stagea_retention_features(features)

    observed = label.observed_mask.to(dtype=torch.bool)
    return StageARetentionFeatureBatch(
        features=features,
        utility_raw=utility,
        observed_mask=observed,
        label_provenance={"source": "stagea_llada_trace", "sample_id": str(label.sample_id), "block_index": int(label.block_index)},
    )


def save_retention_feature_batch_direct(batch: StageARetentionFeatureBatch, path: str | Path) -> None:
    """Save a StageARetentionFeatureBatch to disk without a StageATeacherLabelArtifact wrapper."""
    payload: dict[str, RetentionPayloadValue] = {
        "retention_feature_schema": STAGEA_RETENTION_FEATURE_SCHEMA,
        "retention_feature_contract": FEATURE_CONTRACT,
        "retention_feature_values": batch.features.values.detach().cpu(),
        "retention_feature_layer_indices": batch.features.layer_indices.detach().cpu(),
        "candidate_positions": batch.features.candidate_positions.detach().cpu(),
        "retention_feature_source_metadata": dict(batch.features.source_metadata),
        "utility_raw": batch.utility_raw.detach().cpu(),
        "observed_mask": batch.observed_mask.detach().cpu(),
        "retention_label_provenance": dict(batch.label_provenance),
    }
    out = pt_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)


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


def _runtime_rows(
    frame: StageAFrameState | Frame,
    block_mask: torch.Tensor,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...], tuple[float, ...], int, int]:
    match frame:
        case StageAFrameState():
            decision = build_stagea_decision(frame)
            active_positions = tuple(range(frame.prompt_length + frame.active_block_start, frame.prompt_length + frame.active_block_end))
            rows = tuple(_state_row(frame, candidate.position) for candidate in decision.candidates)
            return tuple(row[0] for row in rows), tuple(row[1] for row in rows), tuple(_normalized_frontier_distance(row[0], active_positions, frame.total_length) for row in rows), tuple(row[2] for row in rows), frame.block_index, frame.decision_step
        case Frame():
            return _frame_rows(frame, block_mask)


def _state_row(frame: StageAFrameState, absolute_position: int) -> tuple[int, int, float]:
    response_position = absolute_position - frame.prompt_length
    return absolute_position, response_position, float(absolute_position) / float(frame.total_length)


def _frame_rows(frame: Frame, block_mask: torch.Tensor) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...], tuple[float, ...], int, int]:
    generated = frame.generated_tokens.unsqueeze(0) if frame.generated_tokens.dim() == 1 else frame.generated_tokens
    prompts = frame.prompts.unsqueeze(0) if frame.prompts.dim() == 1 else frame.prompts
    mask = block_mask.unsqueeze(0) if block_mask.dim() == 1 else block_mask
    if generated.size(0) != 1 or mask.shape != generated.shape:
        raise RecordSchemaError("block_mask", "single-row shape matching generated_tokens", tuple(block_mask.shape))
    active = torch.nonzero(mask[0], as_tuple=False).flatten()
    if active.numel() == 0:
        raise RecordSchemaError("block_mask", "at least one active response position", "empty")
    response_positions = tuple(int(pos) for pos in torch.nonzero(~mask[0], as_tuple=False).flatten().tolist())
    positions = tuple(int(prompts.size(1) + pos) for pos in response_positions)
    active_positions = tuple(int(prompts.size(1) + pos) for pos in active.tolist())
    seq_len = int(prompts.size(1) + generated.size(1))
    distances = tuple(_normalized_frontier_distance(position, active_positions, seq_len) for position in positions)
    absolute = tuple(float(position) / float(seq_len) for position in positions)
    return positions, response_positions, distances, absolute, int(active.min().item()), _frame_decision_step(frame)


def _batch_from_payload(payload: Mapping[str, ArtifactValue]) -> StageARetentionFeatureBatch:
    if payload.get("retention_feature_schema") != STAGEA_RETENTION_FEATURE_SCHEMA:
        raise RecordSchemaError("retention_feature_schema", STAGEA_RETENTION_FEATURE_SCHEMA, str(payload.get("retention_feature_schema")))
    if tuple(payload.get("retention_feature_contract", ())) != FEATURE_CONTRACT:
        raise RecordSchemaError("retention_feature_contract", str(FEATURE_CONTRACT), str(payload.get("retention_feature_contract")))
    features = StageARetentionFeatures(
        values=_tensor(payload, "retention_feature_values"),
        layer_indices=_tensor(payload, "retention_feature_layer_indices"),
        candidate_positions=_tensor(payload, "candidate_positions"),
        source_metadata=_metadata(payload, "retention_feature_source_metadata"),
    )
    validate_stagea_retention_features(features)
    utility = _tensor(payload, "utility_raw").to(dtype=torch.float32)
    observed = _tensor(payload, "observed_mask")
    _expect_training_targets(utility, observed, features)
    provenance = payload.get("retention_label_provenance")
    if not isinstance(provenance, dict):
        raise RecordSchemaError("retention_label_provenance", "metadata dict", type(provenance).__name__)
    return StageARetentionFeatureBatch(features=features, utility_raw=utility, observed_mask=observed, label_provenance=provenance)


def _expect_training_targets(utility: torch.Tensor, observed: torch.Tensor, features: StageARetentionFeatures) -> None:
    if utility.shape != features.values.shape[:2] or not torch.is_floating_point(utility):
        raise RecordSchemaError("utility_raw", f"floating shape {tuple(features.values.shape[:2])}", tuple(utility.shape))
    if observed.shape != utility.shape or observed.dtype != torch.bool:
        raise RecordSchemaError("observed_mask", f"torch.bool shape {tuple(utility.shape)}", tuple(observed.shape))
    if not bool(observed.any()):
        raise RecordSchemaError("observed_mask", "at least one observed label", "all false")


def _select_cache_values(name: str, values: torch.Tensor, absolute: torch.Tensor, response: torch.Tensor) -> torch.Tensor:
    if values.shape[1] == absolute.numel():
        return values
    index = absolute if int(absolute.max().item()) < values.shape[1] else response
    if int(index.max().item()) >= values.shape[1]:
        raise RecordSchemaError(name, "candidate, absolute-position, or response-position width", tuple(values.shape))
    return values.index_select(dim=1, index=index)


def _cache_values_from(
    cache_state: StageBMixedCacheState,
    names: tuple[str, ...],
    absolute: torch.Tensor,
    response: torch.Tensor,
) -> tuple[torch.Tensor, str] | None:
    for name in names:
        value = getattr(cache_state, name, None)
        if value is None:
            continue
        if not isinstance(value, torch.Tensor):
            raise RecordSchemaError(name, "torch.Tensor", type(value).__name__)
        return _select_cache_values(name, value, absolute, response), f"cache_state.{name}"
    return None


def _importance_proxy(
    cache_state: StageBMixedCacheState,
    absolute_index: torch.Tensor,
    response_index: torch.Tensor,
    age: torch.Tensor,
    frontier: torch.Tensor,
    absolute: torch.Tensor,
) -> tuple[torch.Tensor, str]:
    values = _cache_values_from(cache_state, ("token_importance_ema",), absolute_index, response_index)
    if values is None:
        return _importance_prior(age, frontier, absolute), "normalized_inverse_age_frontier_absolute_position"
    return values[0].to(dtype=torch.float32).clamp(0.0, 1.0), values[1]


def _cache_values_or_zero(
    cache_state: StageBMixedCacheState,
    names: tuple[str, ...],
    absolute: torch.Tensor,
    response: torch.Tensor,
    fallback_shape: torch.Tensor,
) -> tuple[torch.Tensor, str]:
    values = _cache_values_from(cache_state, names, absolute, response)
    return (torch.zeros_like(fallback_shape), "unavailable_zero") if values is None else (values[0].to(dtype=torch.float32), values[1])


def _importance_prior(age: torch.Tensor, frontier: torch.Tensor, absolute: torch.Tensor) -> torch.Tensor:
    inverse_age = torch.reciprocal(age + 1.0)
    inverse_frontier = 1.0 - frontier.clamp(0.0, 1.0)
    inverse_position = 1.0 - absolute.clamp(0.0, 1.0)
    return ((inverse_age + inverse_frontier.unsqueeze(0) + inverse_position.unsqueeze(0)) / 3.0).clamp(0.0, 1.0)


def _metadata(payload: Mapping[str, ArtifactValue], key: str) -> Mapping[str, JsonValue]:
    value = payload.get(key, {})
    if not isinstance(value, dict):
        raise RecordSchemaError(key, "metadata dict", type(value).__name__)
    _expect_metadata(key, value)
    return value


def _expect_metadata(name: str, metadata: Mapping[str, JsonValue]) -> None:
    valid = all(isinstance(key, str) and isinstance(value, bool | float | int | str) for key, value in metadata.items())
    if not valid:
        raise RecordSchemaError(name, "JSON-scalar metadata mapping", "non-json")


def _expect_retention_label(artifact: StageATeacherLabelArtifact) -> None:
    if artifact.teacher_name != STAGEA_RETENTION_LABEL_SCHEMA and artifact.cost_metadata.get("retention_label_schema") != STAGEA_RETENTION_LABEL_SCHEMA:
        raise RecordSchemaError("retention_label_schema", STAGEA_RETENTION_LABEL_SCHEMA, artifact.teacher_name)


def _label_provenance(artifact: StageATeacherLabelArtifact) -> dict[str, JsonValue]:
    return {"retention_label_schema": STAGEA_RETENTION_LABEL_SCHEMA, "sample_id": artifact.sample_id, "current_attention_teacher": str(artifact.cost_metadata.get("current_attention_teacher", "")), "future_attention_teacher": str(artifact.cost_metadata.get("future_attention_teacher", "")), "training_only": True}


def _expect_candidate_positions(values: torch.Tensor, candidates: int) -> None:
    if values.shape != (candidates,) or values.dtype != torch.long:
        raise RecordSchemaError("candidate_positions", f"torch.int64 shape {(candidates,)}", tuple(values.shape))
    if values.numel() == 0 or not bool(torch.all(values[1:] > values[:-1])):
        raise RecordSchemaError("candidate_positions", "unique sorted absolute token positions", tuple(values.tolist()))


def _tensor(payload: Mapping[str, ArtifactValue], key: str) -> torch.Tensor:
    value = payload.get(key)
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value


def _expect_tensor_equal(name: str, expected: torch.Tensor, actual: torch.Tensor) -> None:
    if not torch.equal(expected, actual):
        raise RecordSchemaError(name, f"{tuple(expected.tolist())}", tuple(actual.tolist()))


def _normalized_frontier_distance(candidate_position: int, active_positions: tuple[int, ...], seq_len: int) -> float:
    return float(min(abs(candidate_position - active_position) for active_position in active_positions)) / float(seq_len)


def _frame_decision_step(frame: Frame) -> int:
    steps = frame.steps[frame.steps >= 0]
    if steps.numel() == 0:
        return 0
    return int(steps.max().item())


def _pt_paths(path: Path) -> tuple[Path, ...]:
    if path.is_file():
        return (pt_path(path),)
    if not path.exists():
        raise RecordSchemaError("retention features", "existing file or directory", str(path))
    return tuple(sorted(pt_path(item) for item in path.rglob("*.pt")))
