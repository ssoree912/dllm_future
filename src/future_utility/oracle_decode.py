from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

import torch
import torch.nn.functional as F

from .dataset_sampling import SamplingStrategy, derive_sampling_metadata, select_jsonl_samples
from .oracle_records import OracleRecord, save_oracle_record
from .records import JsonValue, RecordSchemaError

OracleBackendName: TypeAlias = Literal["synthetic", "llada"]


@dataclass(frozen=True, slots=True)
class OracleDecodeConfig:
    backend: OracleBackendName = "synthetic"
    dataset_name: str = "gsm8k"
    model_name: str = "synthetic-full-kv-oracle"
    model_path: str = "synthetic://full-kv-oracle"
    device: str = "cuda"
    dtype: str = "bfloat16"
    attention_impl: str = "eager"
    sampling_strategy: SamplingStrategy = "representative"
    sampling_seed: int = 42
    max_decode_tokens: int = 2
    layer_indices: tuple[int, ...] = (0,)
    hidden_dim: int = 4
    num_heads: int = 2
    vocab_size: int = 64

    @property
    def generation_config_json(self) -> str:
        return json.dumps(_config_payload(self), sort_keys=True)

    @property
    def config_hash(self) -> str:
        encoded = self.generation_config_json.encode("utf-8")
        return hashlib.sha1(encoded).hexdigest()[:12]


def collect_oracle_records(
    *,
    dataset_path: str | Path,
    output_dir: str | Path,
    config: OracleDecodeConfig,
    limit: int,
) -> list[Path]:
    if limit <= 0:
        raise RecordSchemaError("limit", "> 0", str(limit))
    dataset = Path(dataset_path)
    if not dataset.exists():
        raise RecordSchemaError("dataset", "dataset not found", str(dataset))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    match config.backend:
        case "synthetic":
            return _collect_synthetic_records(dataset, out, config=config, limit=limit)
        case "llada":
            from .llada_backend import collect_llada_oracle_records

            return collect_llada_oracle_records(
                dataset_path=dataset,
                output_dir=out,
                config=config,
                limit=limit,
                model_path=config.model_path,
            )
        case unreachable:
            raise RecordSchemaError("backend", "synthetic|llada", str(unreachable))


def _collect_synthetic_records(
    dataset: Path,
    out: Path,
    *,
    config: OracleDecodeConfig,
    limit: int,
) -> list[Path]:
    written: list[Path] = []
    samples = select_jsonl_samples(
        dataset,
        limit=limit,
        strategy=config.sampling_strategy,
        seed=config.sampling_seed,
    )
    for write_idx, sample in enumerate(samples):
        record = build_synthetic_oracle_record(sample.row, index=sample.source_index, config=config)
        path = out / f"{write_idx:06d}-{record.sample_id}.pt"
        save_oracle_record(record, path)
        written.append(path)
    return written


def build_synthetic_oracle_record(
    sample: Mapping[str, JsonValue],
    *,
    index: int,
    config: OracleDecodeConfig,
) -> OracleRecord:
    _validate_config(config)
    question = _string_field(sample, "question", fallback="")
    answer = _string_field(sample, "answer", fallback=_string_field(sample, "final_answer", fallback=""))
    prompt_ids = _tokenize(question)
    decode_ids = _tokenize(answer)[: config.max_decode_tokens]
    if not decode_ids:
        decode_ids = [0]
    input_ids = torch.tensor(prompt_ids + decode_ids, dtype=torch.long)
    prompt_len = len(prompt_ids)
    decode_count = len(decode_ids)
    seq_len = int(input_ids.numel())
    candidate_indices = torch.arange(prompt_len, dtype=torch.long)
    decode_indices = torch.arange(prompt_len, prompt_len + decode_count, dtype=torch.long)
    layer_indices = config.layer_indices
    hidden_all = _hidden_states(input_ids, layer_indices, config.hidden_dim)
    hidden_candidates = hidden_all.index_select(dim=1, index=candidate_indices)
    attention = _attention(layer_indices, decode_count, config.num_heads, seq_len)
    key_states, value_states = _kv_states(input_ids, layer_indices, config.num_heads, config.hidden_dim)
    logits = _logits(decode_ids, decode_count, config.vocab_size)
    sample_id = _sample_id(sample, index)
    split = _string_field(sample, "split", fallback="unknown")
    sampling_metadata = derive_sampling_metadata(sample)
    return OracleRecord(
        sample_id=sample_id,
        dataset_name=config.dataset_name,
        split=split,
        model_name=config.model_name,
        decoding_config_hash=config.config_hash,
        input_ids=input_ids,
        prompt_len=prompt_len,
        confirmed_token_ids=torch.tensor(decode_ids, dtype=torch.long),
        decision_step=0,
        block_index=0,
        active_seq_idx=torch.tensor([0], dtype=torch.long),
        active_seq_mask=torch.tensor([True], dtype=torch.bool),
        active_q_mask=torch.ones((1, seq_len), dtype=torch.bool),
        candidate_indices=candidate_indices,
        decode_indices=decode_indices,
        layer_indices=layer_indices,
        hidden_states=hidden_candidates,
        logits_full=logits,
        attention=attention,
        key_states=key_states,
        value_states=value_states,
        token_weights=torch.ones(decode_count, dtype=torch.float32),
        metadata={
            "full_kv_oracle": True,
            "oracle_backend": "synthetic",
            "model_path": config.model_path,
            "dataset_source_index": index,
            "sampling_strategy": config.sampling_strategy,
            "sampling_seed": config.sampling_seed,
            "candidate_index_semantics": "absolute_input_positions",
            "decode_index_semantics": "absolute_input_positions",
            "attention_impl": config.attention_impl,
            "generation_config_json": config.generation_config_json,
            **sampling_metadata.to_flat_metadata(),
        },
    )


def _config_payload(config: OracleDecodeConfig) -> dict[str, JsonValue | tuple[int, ...]]:
    return {
        "backend": config.backend,
        "dataset_name": config.dataset_name,
        "model_name": config.model_name,
        "model_path": config.model_path,
        "device": config.device,
        "dtype": config.dtype,
        "attention_impl": config.attention_impl,
        "sampling_strategy": config.sampling_strategy,
        "sampling_seed": config.sampling_seed,
        "max_decode_tokens": config.max_decode_tokens,
        "layer_indices": config.layer_indices,
        "hidden_dim": config.hidden_dim,
        "num_heads": config.num_heads,
        "vocab_size": config.vocab_size,
    }

def _validate_config(config: OracleDecodeConfig) -> None:
    match config.backend:
        case "synthetic" | "llada":
            pass
        case unreachable:
            raise RecordSchemaError("backend", "synthetic|llada", str(unreachable))
    if config.max_decode_tokens <= 0:
        raise RecordSchemaError("max_decode_tokens", "> 0", str(config.max_decode_tokens))
    if config.hidden_dim <= 0:
        raise RecordSchemaError("hidden_dim", "> 0", str(config.hidden_dim))
    if config.num_heads <= 0:
        raise RecordSchemaError("num_heads", "> 0", str(config.num_heads))
    if config.hidden_dim % config.num_heads != 0:
        raise RecordSchemaError("hidden_dim", "multiple of num_heads", str(config.hidden_dim))
    if not config.layer_indices:
        raise RecordSchemaError("layer_indices", "non-empty", "empty")


def _string_field(sample: Mapping[str, JsonValue], key: str, *, fallback: str) -> str:
    value = sample.get(key, fallback)
    return value if isinstance(value, str) else str(value)


def _sample_id(sample: Mapping[str, JsonValue], index: int) -> str:
    raw = sample.get("unique_id", sample.get("id", f"sample-{index:06d}"))
    return str(raw).replace("/", "_")


def _tokenize(text: str) -> list[int]:
    parts = text.split()
    if not parts:
        return [0]
    return [1 + (sum(ord(char) for char in part) % 62) for part in parts]


def _hidden_states(input_ids: torch.Tensor, layer_indices: tuple[int, ...], hidden_dim: int) -> torch.Tensor:
    positions = torch.arange(input_ids.numel(), dtype=torch.float32)
    dims = torch.arange(hidden_dim, dtype=torch.float32)
    layers = []
    for layer_idx in layer_indices:
        base = input_ids.to(torch.float32).unsqueeze(-1)
        layer = (base + positions.unsqueeze(-1) + dims + float(layer_idx + 1)) / 100.0
        layers.append(layer)
    return torch.stack(layers, dim=0)


def _attention(
    layer_indices: tuple[int, ...],
    decode_count: int,
    num_heads: int,
    seq_len: int,
) -> torch.Tensor:
    positions = torch.arange(seq_len, dtype=torch.float32)
    layers = []
    for layer_idx in layer_indices:
        decode_rows = []
        for decode_idx in range(decode_count):
            heads = []
            for head_idx in range(num_heads):
                scores = positions + float(layer_idx + decode_idx + head_idx + 1)
                heads.append(F.softmax(scores, dim=-1))
            decode_rows.append(torch.stack(heads, dim=0))
        layers.append(torch.stack(decode_rows, dim=0))
    return torch.stack(layers, dim=0)


def _kv_states(
    input_ids: torch.Tensor,
    layer_indices: tuple[int, ...],
    num_heads: int,
    hidden_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = hidden_dim // num_heads
    hidden = _hidden_states(input_ids, layer_indices, hidden_dim).reshape(
        len(layer_indices),
        input_ids.numel(),
        num_heads,
        head_dim,
    )
    key = hidden.permute(0, 2, 1, 3).contiguous()
    value = (hidden + 0.5).permute(0, 2, 1, 3).contiguous()
    return key, value


def _logits(decode_ids: list[int], decode_count: int, vocab_size: int) -> torch.Tensor:
    logits = torch.zeros((decode_count, vocab_size), dtype=torch.float32)
    for row, token_id in enumerate(decode_ids):
        logits[row, token_id % vocab_size] = 4.0
    return logits
