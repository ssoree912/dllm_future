from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import FrozenInstanceError, dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Final, TypeAlias

import torch
from torch.serialization import safe_globals

from .teachers import TeacherName

SCHEMA_VERSION: Final = 1

JsonValue: TypeAlias = bool | float | int | str
Metadata: TypeAlias = Mapping[str, JsonValue]
ArtifactValue: TypeAlias = JsonValue | Metadata | torch.Tensor | tuple[int, ...]
RecordSchemaErrorInternalValue: TypeAlias = (
    TracebackType | BaseException | bool | list[str] | None
)
RECORD_SCHEMA_ERROR_INTERNAL_ATTRS: Final = frozenset(
    {"__traceback__", "__context__", "__cause__", "__suppress_context__", "__notes__"}
)


@dataclass(frozen=True, slots=True)
class RecordSchemaError(ValueError):
    name: str
    expected: str
    actual: tuple[int, ...] | str

    def __str__(self) -> str:
        return f"{self.name} expected {self.expected}, got {self.actual}"


def _set_record_schema_error_attr(
    error: RecordSchemaError,
    name: str,
    value: RecordSchemaErrorInternalValue,
) -> None:
    if name in RECORD_SCHEMA_ERROR_INTERNAL_ATTRS:
        BaseException.__setattr__(error, name, value)
        return
    raise FrozenInstanceError(f"cannot assign to field {name!r}")


RecordSchemaError.__setattr__ = _set_record_schema_error_attr


@dataclass(frozen=True, slots=True)
class TeacherLabelArtifact:
    sample_id: str
    dataset_name: str
    split: str
    model_name: str
    decoding_config_hash: str
    input_ids: torch.Tensor
    prompt_len: int
    confirmed_token_ids: torch.Tensor
    decision_step: int
    block_index: int
    active_seq_idx: torch.Tensor
    active_seq_mask: torch.Tensor
    active_q_mask: torch.Tensor
    candidate_indices: torch.Tensor
    decode_indices: torch.Tensor
    layer_indices: tuple[int, ...]
    hidden_states: torch.Tensor
    logits_full: torch.Tensor
    token_weights: torch.Tensor
    teacher_name: TeacherName
    teacher_raw: torch.Tensor
    teacher_norm: torch.Tensor
    metadata: Metadata = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    @property
    def uses_attention_at_inference(self) -> bool:
        return bool(self.metadata.get("uses_attention_at_inference", False))

    def __post_init__(self) -> None:
        _expect_version(self.schema_version)
        _expect_rank("input_ids", self.input_ids, 1)
        _expect_rank("confirmed_token_ids", self.confirmed_token_ids, 1)
        _expect_rank("active_seq_idx", self.active_seq_idx, 1)
        _expect_rank("active_seq_mask", self.active_seq_mask, 1)
        _expect_rank("active_q_mask", self.active_q_mask, 2)
        _expect_rank("candidate_indices", self.candidate_indices, 1)
        _expect_rank("decode_indices", self.decode_indices, 1)
        _expect_rank("hidden_states", self.hidden_states, 3)
        _expect_rank("logits_full", self.logits_full, 2)
        _expect_rank("token_weights", self.token_weights, 1)
        _expect_rank("teacher_raw", self.teacher_raw, 2)
        _expect_rank("teacher_norm", self.teacher_norm, 2)
        _expect_positive_width("candidate_indices", self.candidate_indices)
        _expect_positive_width("layer_indices", self.layer_indices)
        _expect_matching_shape("teacher_norm", self.teacher_raw.shape, self.teacher_norm.shape)
        _expect_size("confirmed_token_ids", self.decode_indices.numel(), self.confirmed_token_ids.numel())
        _expect_size("teacher_raw layers", len(self.layer_indices), self.teacher_raw.size(0))
        _expect_size("teacher_raw candidates", self.candidate_indices.numel(), self.teacher_raw.size(1))
        _expect_size("hidden_states layers", len(self.layer_indices), self.hidden_states.size(0))
        _expect_size("hidden_states candidates", self.candidate_indices.numel(), self.hidden_states.size(1))
        _expect_size("logits_full decode", self.decode_indices.numel(), self.logits_full.size(0))
        expect_confirmed_token_ids(self.confirmed_token_ids, vocab_size=int(self.logits_full.size(-1)))
        _expect_size("token_weights decode", self.decode_indices.numel(), self.token_weights.numel())

    def to_payload(self) -> dict[str, ArtifactValue]:
        return {
            "schema_version": self.schema_version,
            "sample_id": self.sample_id,
            "dataset_name": self.dataset_name,
            "split": self.split,
            "model_name": self.model_name,
            "decoding_config_hash": self.decoding_config_hash,
            "input_ids": self.input_ids.detach().cpu(),
            "prompt_len": self.prompt_len,
            "confirmed_token_ids": self.confirmed_token_ids.detach().cpu(),
            "decision_step": self.decision_step,
            "block_index": self.block_index,
            "active_seq_idx": self.active_seq_idx.detach().cpu(),
            "active_seq_mask": self.active_seq_mask.detach().cpu(),
            "active_q_mask": self.active_q_mask.detach().cpu(),
            "candidate_indices": self.candidate_indices.detach().cpu(),
            "decode_indices": self.decode_indices.detach().cpu(),
            "layer_indices": self.layer_indices,
            "hidden_states": self.hidden_states.detach().cpu(),
            "logits_full": self.logits_full.detach().cpu(),
            "token_weights": self.token_weights.detach().cpu(),
            "teacher_name": self.teacher_name.value,
            "teacher_raw": self.teacher_raw.detach().cpu(),
            "teacher_norm": self.teacher_norm.detach().cpu(),
            "metadata": dict(self.metadata),
        }


def save_teacher_artifact(artifact: TeacherLabelArtifact, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact.to_payload(), out)


def load_artifact_payload(path: str | Path) -> Mapping[str, ArtifactValue]:
    try:
        with safe_globals([]):
            payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as exc:
        raise RecordSchemaError("artifact payload", "weights-only tensor payload", type(exc).__name__) from exc
    if not isinstance(payload, dict):
        raise RecordSchemaError("artifact payload", "dict", type(payload).__name__)
    return payload


def load_teacher_artifact(path: str | Path) -> TeacherLabelArtifact:
    payload = load_artifact_payload(path)
    return TeacherLabelArtifact(
        schema_version=_int(payload, "schema_version"),
        sample_id=_str(payload, "sample_id"),
        dataset_name=_str(payload, "dataset_name"),
        split=_str(payload, "split"),
        model_name=_str(payload, "model_name"),
        decoding_config_hash=_str(payload, "decoding_config_hash"),
        input_ids=_tensor(payload, "input_ids"),
        prompt_len=_int(payload, "prompt_len"),
        confirmed_token_ids=_tensor(payload, "confirmed_token_ids"),
        decision_step=_int(payload, "decision_step"),
        block_index=_int(payload, "block_index"),
        active_seq_idx=_tensor(payload, "active_seq_idx"),
        active_seq_mask=_tensor(payload, "active_seq_mask"),
        active_q_mask=_tensor(payload, "active_q_mask"),
        candidate_indices=_tensor(payload, "candidate_indices"),
        decode_indices=_tensor(payload, "decode_indices"),
        layer_indices=_layer_indices(payload, "layer_indices"),
        hidden_states=_tensor(payload, "hidden_states"),
        logits_full=_tensor(payload, "logits_full"),
        token_weights=_tensor(payload, "token_weights"),
        teacher_name=TeacherName(_str(payload, "teacher_name")),
        teacher_raw=_tensor(payload, "teacher_raw"),
        teacher_norm=_tensor(payload, "teacher_norm"),
        metadata=_metadata(payload, "metadata"),
    )


def candidate_hidden_states(
    hidden_states: torch.Tensor,
    *,
    active_seq_idx: torch.Tensor,
    candidate_indices: torch.Tensor,
) -> torch.Tensor:
    _expect_rank("hidden_states", hidden_states, 4)
    _expect_rank("active_seq_idx", active_seq_idx, 1)
    _expect_rank("candidate_indices", candidate_indices, 1)
    if active_seq_idx.numel() != 1:
        raise RecordSchemaError("active_seq_idx", "exactly one active sequence", tuple(active_seq_idx.shape))
    active_idx = int(active_seq_idx.item())
    if active_idx < 0 or active_idx >= hidden_states.size(0):
        raise RecordSchemaError("active_seq_idx", f"value in [0, {hidden_states.size(0)})", str(active_idx))
    candidates = candidate_indices.to(device=hidden_states.device, dtype=torch.long)
    if torch.any((candidates < 0) | (candidates >= hidden_states.size(2))):
        raise RecordSchemaError(
            "candidate_indices",
            f"values in [0, {hidden_states.size(2)})",
            tuple(candidate_indices.shape),
        )
    return hidden_states[active_idx].index_select(dim=1, index=candidates)


def _expect_version(version: int) -> None:
    if version != SCHEMA_VERSION:
        raise RecordSchemaError("schema_version", str(SCHEMA_VERSION), str(version))


def _expect_rank(name: str, tensor: torch.Tensor, rank: int) -> None:
    if tensor.dim() != rank:
        raise RecordSchemaError(name, f"rank {rank}", tuple(tensor.shape))


def _expect_positive_width(name: str, values: torch.Tensor | tuple[int, ...]) -> None:
    if len(values) == 0:
        raise RecordSchemaError(name, "non-empty", "empty")


def _expect_matching_shape(name: str, expected: torch.Size, actual: torch.Size) -> None:
    if tuple(expected) != tuple(actual):
        raise RecordSchemaError(name, str(tuple(expected)), tuple(actual))


def _expect_size(name: str, expected: int, actual: int) -> None:
    if expected != actual:
        raise RecordSchemaError(name, str(expected), str(actual))


def expect_confirmed_token_ids(values: torch.Tensor, *, vocab_size: int) -> None:
    if values.dtype == torch.bool or torch.is_floating_point(values) or torch.is_complex(values):
        raise RecordSchemaError("confirmed_token_ids", "integer token ids", str(values.dtype))
    if torch.any((values < 0) | (values >= vocab_size)):
        raise RecordSchemaError("confirmed_token_ids", f"values in [0, {vocab_size})", tuple(values.shape))


def _tensor(payload: Mapping[str, ArtifactValue], key: str) -> torch.Tensor:
    value = payload[key]
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value


def _str(payload: Mapping[str, ArtifactValue], key: str) -> str:
    value = payload[key]
    if not isinstance(value, str):
        raise RecordSchemaError(key, "str", type(value).__name__)
    return value


def _int(payload: Mapping[str, ArtifactValue], key: str) -> int:
    value = payload[key]
    if not isinstance(value, int):
        raise RecordSchemaError(key, "int", type(value).__name__)
    return value


def _layer_indices(payload: Mapping[str, ArtifactValue], key: str) -> tuple[int, ...]:
    value = payload[key]
    if not isinstance(value, tuple) or not all(isinstance(item, int) for item in value):
        raise RecordSchemaError(key, "tuple[int, ...]", type(value).__name__)
    return value


def _metadata(payload: Mapping[str, ArtifactValue], key: str) -> Metadata:
    value = payload[key]
    if not isinstance(value, dict):
        raise RecordSchemaError(key, "metadata dict", type(value).__name__)
    return value
