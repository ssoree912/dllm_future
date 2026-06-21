from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeAlias, assert_never

import torch

from .records import ArtifactValue, RecordSchemaError, load_artifact_payload
from .stagea_record_payloads import artifact_from_payload
from .stagea_records import StageATeacherLabelArtifact, save_stagea_label_artifact

AttentionTeacher: TypeAlias = Literal["current-attention", "future-attention", "future-attention-value-norm"]
AttentionQueryPrefix: TypeAlias = Literal["decision", "horizon"]

CURRENT_ATTENTION_SIGNAL: Final = "current_attention_baseline"
FUTURE_ATTENTION_SIGNAL: Final = "future_attention_teacher"
FUTURE_ATTENTION_VALUE_NORM_SIGNAL: Final = "future_attention_value_norm"


@dataclass(frozen=True, slots=True)
class LabelWriteResult:
    signal: str
    labels_written: int
    paths: tuple[Path, ...]

    def to_jsonable(self) -> dict[str, bool | int | str | list[str]]:
        return {
            "signal": self.signal,
            "labels_written": self.labels_written,
            "uses_attention_at_inference": False,
            "paths": [str(path) for path in self.paths],
        }


@dataclass(frozen=True, slots=True)
class AttentionQuerySelection:
    prefix: AttentionQueryPrefix
    required_positions: frozenset[int]


def build_attention_label(path: str | Path, *, teacher: AttentionTeacher) -> StageATeacherLabelArtifact:
    payload = load_artifact_payload(path)
    record = artifact_from_payload(payload)
    raw = _raw_attention_utility(payload, record, teacher)
    observed = torch.ones_like(raw, dtype=torch.bool)
    return StageATeacherLabelArtifact(
        sample_id=record.sample_id,
        dataset_name=record.dataset_name,
        split=record.split,
        model_name=record.model_name,
        decoding_config_hash=record.decoding_config_hash,
        input_ids=record.input_ids,
        prompt_len=record.prompt_len,
        block_index=record.block_index,
        decision_step=record.decision_step,
        candidate_scope=record.candidate_scope,
        candidate_positions=record.candidate_positions,
        protected_prompt_positions=record.protected_prompt_positions,
        protected_active_positions=record.protected_active_positions,
        decision_protocol=record.decision_protocol,
        horizon_events=record.horizon_events,
        layer_indices=record.layer_indices,
        teacher_name=_signal_name(teacher),
        utility_raw=raw,
        utility_normalized=torch.softmax(raw, dim=1),
        observed_mask=observed,
        valid_layer_flags=torch.ones(len(record.layer_indices), dtype=torch.bool),
        raw_scale_summary=_raw_scale_summary(raw),
        cost_metadata=_cost_metadata(record, teacher),
        coverage_metadata={"observed_fraction": 1.0},
    )


def label_attention_records(records: str | Path, out: str | Path, *, teacher: AttentionTeacher) -> LabelWriteResult:
    input_paths = _record_paths(records)
    output_dir = Path(out)
    written: list[Path] = []
    signal = _signal_name(teacher)
    for input_path in input_paths:
        artifact = build_attention_label(input_path, teacher=teacher)
        label_path = output_dir / f"{Path(input_path).stem}-{signal}.pt"
        save_stagea_label_artifact(artifact, label_path)
        written.append(label_path)
    return LabelWriteResult(signal=signal, labels_written=len(written), paths=tuple(written))


def attach_synthetic_attention(paths: Sequence[str | Path]) -> None:
    for path in paths:
        payload = dict(load_artifact_payload(path))
        record = artifact_from_payload(payload)
        payload.update(_synthetic_attention_payload(record))
        torch.save(payload, Path(path))


def _raw_attention_utility(
    payload: Mapping[str, ArtifactValue],
    record: StageATeacherLabelArtifact,
    teacher: AttentionTeacher,
) -> torch.Tensor:
    match teacher:
        case "current-attention":
            selection = AttentionQuerySelection("decision", _tensor_positions(record.protected_active_positions))
            return _attention_sum(payload, record, selection)
        case "future-attention":
            return _future_attention_sum(payload, record)
        case "future-attention-value-norm":
            raw = _future_attention_sum(payload, record)
            norms = _value_norms(payload, record)
            return raw * norms.index_select(dim=1, index=_candidate_indices(record))
        case unreachable:
            assert_never(unreachable)


def _future_attention_sum(payload: Mapping[str, ArtifactValue], record: StageATeacherLabelArtifact) -> torch.Tensor:
    selection = AttentionQuerySelection("horizon", frozenset(event.position for event in record.horizon_events))
    return _attention_sum(payload, record, selection)


def _attention_sum(
    payload: Mapping[str, ArtifactValue],
    record: StageATeacherLabelArtifact,
    selection: AttentionQuerySelection,
) -> torch.Tensor:
    prefix = selection.prefix
    query_positions = selection.required_positions
    weights = _attention_weights(payload, f"{prefix}_attention_weights", record)
    positions = _query_positions(payload, f"{prefix}_attention_query_positions", weights.size(1))
    if not query_positions:
        raise RecordSchemaError(f"{prefix}_attention_query_positions", "at least one required query", "none")
    present_positions = frozenset(int(position) for position in positions.tolist())
    missing_positions = tuple(sorted(query_positions.difference(present_positions)))
    if missing_positions:
        raise RecordSchemaError(
            f"{prefix}_attention_query_positions",
            f"rows for required query positions {tuple(sorted(query_positions))}",
            f"missing {missing_positions}",
        )
    selected = [index for index, position in enumerate(positions.tolist()) if int(position) in query_positions]
    raw = weights.index_select(dim=1, index=torch.tensor(selected, dtype=torch.long))
    result = raw.index_select(dim=2, index=_candidate_indices(record)).sum(dim=1)
    if not bool(torch.isfinite(result).all()):
        raise RecordSchemaError(f"{prefix}_attention_weights", "finite attention weights", "nan_or_inf")
    return result


def _attention_weights(
    payload: Mapping[str, ArtifactValue],
    key: str,
    record: StageATeacherLabelArtifact,
) -> torch.Tensor:
    tensor = _payload_tensor(payload, key)
    if tensor.dim() != 3:
        raise RecordSchemaError(key, "rank 3 [layers, queries, seq]", tuple(tensor.shape))
    expected = (len(record.layer_indices), int(record.input_ids.numel()))
    actual = (int(tensor.size(0)), int(tensor.size(2)))
    if actual != expected:
        raise RecordSchemaError(key, f"layers/seq {expected}", str(actual))
    return tensor.to(dtype=torch.float32)


def _query_positions(payload: Mapping[str, ArtifactValue], key: str, queries: int) -> torch.Tensor:
    tensor = _payload_tensor(payload, key)
    if tensor.dim() != 1 or tensor.numel() != queries:
        raise RecordSchemaError(key, f"rank 1 with {queries} queries", tuple(tensor.shape))
    if tensor.dtype == torch.bool or torch.is_floating_point(tensor) or torch.is_complex(tensor):
        raise RecordSchemaError(key, "integer tensor", str(tensor.dtype))
    return tensor.to(dtype=torch.long)


def _value_norms(payload: Mapping[str, ArtifactValue], record: StageATeacherLabelArtifact) -> torch.Tensor:
    tensor = _payload_tensor(payload, "value_norms")
    expected = (len(record.layer_indices), int(record.input_ids.numel()))
    if tensor.dim() != 2 or tuple(tensor.shape) != expected:
        raise RecordSchemaError("value_norms", f"shape {expected}", tuple(tensor.shape))
    return tensor.to(dtype=torch.float32)


def _payload_tensor(payload: Mapping[str, ArtifactValue], key: str) -> torch.Tensor:
    if key not in payload:
        raise RecordSchemaError(key, "present attention tensor", "missing")
    value = payload[key]
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value


def _record_paths(records: str | Path) -> tuple[Path, ...]:
    path = Path(records)
    if path.is_dir():
        paths = tuple(sorted(path.glob("*.pt")))
    else:
        paths = (path,)
    if not paths:
        raise RecordSchemaError("records", "at least one .pt record", "empty")
    return paths


def _candidate_indices(record: StageATeacherLabelArtifact) -> torch.Tensor:
    return torch.tensor(tuple(candidate.position for candidate in record.candidate_positions), dtype=torch.long)


def _tensor_positions(values: torch.Tensor) -> frozenset[int]:
    return frozenset(int(value) for value in values.tolist())


def _signal_name(teacher: AttentionTeacher) -> str:
    match teacher:
        case "current-attention":
            return CURRENT_ATTENTION_SIGNAL
        case "future-attention":
            return FUTURE_ATTENTION_SIGNAL
        case "future-attention-value-norm":
            return FUTURE_ATTENTION_VALUE_NORM_SIGNAL
        case unreachable:
            assert_never(unreachable)


def _cost_metadata(record: StageATeacherLabelArtifact, teacher: AttentionTeacher) -> dict[str, bool | float | int | str]:
    metadata = dict(record.cost_metadata)
    metadata.update(
        {
            "signal": _signal_name(teacher),
            "uses_attention_at_inference": False,
            "attention_source": "dense_trace",
        }
    )
    return metadata


def _raw_scale_summary(values: torch.Tensor) -> dict[str, float]:
    return {"min": float(values.min()), "max": float(values.max()), "mean": float(values.mean())}


def _synthetic_attention_payload(record: StageATeacherLabelArtifact) -> dict[str, torch.Tensor]:
    seq_len = int(record.input_ids.numel())
    active_positions = record.protected_active_positions.to(dtype=torch.long)
    horizon_positions = torch.tensor(tuple(event.position for event in record.horizon_events), dtype=torch.long)
    candidates = _candidate_indices(record)
    decision = torch.zeros((len(record.layer_indices), active_positions.numel(), seq_len), dtype=torch.float32)
    horizon = torch.zeros((len(record.layer_indices), horizon_positions.numel(), seq_len), dtype=torch.float32)
    for layer_index in range(len(record.layer_indices)):
        for query_index in range(active_positions.numel()):
            decision[layer_index, query_index, candidates] = torch.arange(1, candidates.numel() + 1, dtype=torch.float32)
        for query_index, event in enumerate(record.horizon_events):
            horizon[layer_index, query_index, candidates] = float(event.event_step) * torch.arange(candidates.numel(), 0, -1, dtype=torch.float32)
    value_norms = torch.ones((len(record.layer_indices), seq_len), dtype=torch.float32)
    value_norms[:, candidates] = 1.0 + candidates.to(dtype=torch.float32).remainder(5.0)
    return {
        "decision_attention_query_positions": active_positions,
        "decision_attention_weights": decision,
        "horizon_attention_query_positions": horizon_positions,
        "horizon_attention_weights": horizon,
        "value_norms": value_norms,
    }
