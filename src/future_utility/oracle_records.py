from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, TypeAlias

import torch

from .records import JsonValue, Metadata, RecordSchemaError, expect_confirmed_token_ids, load_artifact_payload

ORACLE_SCHEMA_VERSION: Final = 1
OracleValue: TypeAlias = JsonValue | Metadata | torch.Tensor | tuple[int, ...]


@dataclass(frozen=True, slots=True)
class OracleRecord:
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
    attention: torch.Tensor
    token_weights: torch.Tensor
    metadata: Metadata = field(default_factory=dict)
    schema_version: int = ORACLE_SCHEMA_VERSION
    # Optional heavy activations. Persisted only under storage="full"; the
    # compact default drops them because no downstream consumer reads the saved
    # K/V (gradient/LOO re-run the model from input_ids; attention labels use
    # `attention`). See `OracleDecodeConfig.storage`.
    key_states: torch.Tensor | None = None
    value_states: torch.Tensor | None = None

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
        _expect_rank("attention", self.attention, 4)
        _expect_rank("token_weights", self.token_weights, 1)
        _expect_non_empty("candidate_indices", self.candidate_indices.numel())
        _expect_non_empty("decode_indices", self.decode_indices.numel())
        _expect_non_empty("layer_indices", len(self.layer_indices))
        _expect_size("confirmed_token_ids", self.decode_indices.numel(), self.confirmed_token_ids.numel())
        _expect_size("hidden layers", len(self.layer_indices), self.hidden_states.size(0))
        _expect_size("hidden candidates", self.candidate_indices.numel(), self.hidden_states.size(1))
        _expect_size("logits decode", self.decode_indices.numel(), self.logits_full.size(0))
        expect_confirmed_token_ids(self.confirmed_token_ids, vocab_size=int(self.logits_full.size(-1)))
        _expect_size("attention layers", len(self.layer_indices), self.attention.size(0))
        _expect_size("attention decode", self.decode_indices.numel(), self.attention.size(1))
        _expect_size("attention seq", self.input_ids.numel(), self.attention.size(3))
        _expect_optional_kv("key", self.key_states, layers=len(self.layer_indices), seq=self.input_ids.numel())
        _expect_optional_kv("value", self.value_states, layers=len(self.layer_indices), seq=self.input_ids.numel())
        _expect_size("token weights", self.decode_indices.numel(), self.token_weights.numel())
        _expect_positions("candidate_indices", self.candidate_indices, upper_bound=self.input_ids.numel())
        _expect_positions("decode_indices", self.decode_indices, upper_bound=self.input_ids.numel())
        _expect_real_metadata(self.metadata)

    def to_payload(self) -> dict[str, OracleValue]:
        payload: dict[str, OracleValue] = {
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
            "attention": self.attention.detach().cpu(),
            "token_weights": self.token_weights.detach().cpu(),
            "metadata": dict(self.metadata),
        }
        if self.key_states is not None:
            payload["key_states"] = self.key_states.detach().cpu()
        if self.value_states is not None:
            payload["value_states"] = self.value_states.detach().cpu()
        return payload


def save_oracle_record(record: OracleRecord, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(record.to_payload(), out)


def load_oracle_record(path: str | Path) -> OracleRecord:
    payload = load_artifact_payload(path)
    return OracleRecord(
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
        attention=_tensor(payload, "attention"),
        token_weights=_tensor(payload, "token_weights"),
        key_states=_optional_tensor(payload, "key_states"),
        value_states=_optional_tensor(payload, "value_states"),
        metadata=_metadata(payload, "metadata"),
    )


def _expect_version(version: int) -> None:
    if version != ORACLE_SCHEMA_VERSION:
        raise RecordSchemaError("schema_version", str(ORACLE_SCHEMA_VERSION), str(version))


def _expect_rank(name: str, tensor: torch.Tensor, rank: int) -> None:
    if tensor.dim() != rank:
        raise RecordSchemaError(name, f"rank {rank}", tuple(tensor.shape))


def _expect_non_empty(name: str, size: int) -> None:
    if size <= 0:
        raise RecordSchemaError(name, "non-empty", str(size))


def _expect_size(name: str, expected: int, actual: int) -> None:
    if expected != actual:
        raise RecordSchemaError(name, str(expected), str(actual))


def _expect_optional_kv(name: str, tensor: torch.Tensor | None, *, layers: int, seq: int) -> None:
    if tensor is None:
        return
    _expect_rank(f"{name}_states", tensor, 4)
    _expect_size(f"{name} layers", layers, tensor.size(0))
    _expect_size(f"{name} seq", seq, tensor.size(2))


def _expect_positions(name: str, values: torch.Tensor, *, upper_bound: int) -> None:
    if torch.any((values < 0) | (values >= upper_bound)):
        raise RecordSchemaError(name, f"values in [0, {upper_bound})", tuple(values.shape))


def _expect_real_metadata(metadata: Metadata) -> None:
    backend = metadata.get("oracle_backend")
    if backend is None:
        raise RecordSchemaError("oracle_backend", "synthetic|llada", "missing")
    if not isinstance(backend, str):
        raise RecordSchemaError("oracle_backend", "str", type(backend).__name__)
    match backend:
        case "llada":
            _expect_metadata_value(metadata, "full_kv_oracle", True)
            _expect_metadata_value(metadata, "candidate_index_semantics", "absolute_input_positions")
            _expect_metadata_value(metadata, "decode_index_semantics", "absolute_input_positions")
            _expect_metadata_value(metadata, "attention_impl", "eager")
        case "synthetic":
            return
        case unreachable:
            raise RecordSchemaError("oracle_backend", "synthetic|llada", unreachable)


def _expect_metadata_value(metadata: Metadata, key: str, expected: JsonValue) -> None:
    actual = metadata.get(key, "")
    if actual != expected:
        raise RecordSchemaError(key, str(expected), str(actual))


def _tensor(payload: Mapping[str, OracleValue], key: str) -> torch.Tensor:
    value = payload[key]
    if not isinstance(value, torch.Tensor):
        raise RecordSchemaError(key, "torch.Tensor", type(value).__name__)
    return value


def _optional_tensor(payload: Mapping[str, OracleValue], key: str) -> torch.Tensor | None:
    if key not in payload:
        return None
    return _tensor(payload, key)


def _str(payload: Mapping[str, OracleValue], key: str) -> str:
    value = payload[key]
    if not isinstance(value, str):
        raise RecordSchemaError(key, "str", type(value).__name__)
    return value


def _int(payload: Mapping[str, OracleValue], key: str) -> int:
    value = payload[key]
    if not isinstance(value, int):
        raise RecordSchemaError(key, "int", type(value).__name__)
    return value


def _layer_indices(payload: Mapping[str, OracleValue], key: str) -> tuple[int, ...]:
    value = payload[key]
    if not isinstance(value, tuple) or not all(isinstance(item, int) for item in value):
        raise RecordSchemaError(key, "tuple[int, ...]", type(value).__name__)
    return value


def _metadata(payload: Mapping[str, OracleValue], key: str) -> Metadata:
    value = payload[key]
    if not isinstance(value, dict):
        raise RecordSchemaError(key, "metadata dict", type(value).__name__)
    return value
