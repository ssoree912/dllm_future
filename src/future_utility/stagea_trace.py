from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

import torch

from .records import RecordSchemaError
from .stagea_candidates import StageAFrameState, build_stagea_decision
from .stagea_records import (
    StageACandidatePosition,
    StageADecisionProtocol,
    StageAHorizonEvent,
    StageATeacherLabelArtifact,
    load_stagea_label_artifact,
    save_stagea_label_artifact,
)

ORACLE_MODE_DENSE_SEMI_AR: Final = "dense_semi_ar_rollout"
ORACLE_MODE_TEACHER_FORCED: Final = "teacher_forced_forward"
JsonScalar: TypeAlias = bool | float | int | str


@dataclass(frozen=True, slots=True)
class SyntheticTraceConfig:
    dataset_path: Path
    out_dir: Path
    limit: int
    max_new_tokens: int
    block_length: int
    seed: int = 0
    num_layers: int = 1


@dataclass(frozen=True, slots=True)
class DatasetSample:
    sample_id: str
    prompt: str


@dataclass(frozen=True, slots=True)
class BlockSpan:
    block_index: int
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class SyntheticTraceDraft:
    sample: DatasetSample
    config: SyntheticTraceConfig
    input_ids: torch.Tensor
    trace_hash: str


@dataclass(frozen=True, slots=True)
class TraceInspection:
    decision_count: int
    oracle_mode: str
    paths: tuple[str, ...]
    trace_hashes: tuple[str, ...]
    records: tuple[StageATeacherLabelArtifact, ...]

    def to_jsonable(self) -> dict[str, JsonScalar | list[str]]:
        return {
            "decision_count": self.decision_count,
            "oracle_mode": self.oracle_mode,
            "paths": list(self.paths),
            "trace_hashes": list(self.trace_hashes),
        }


def collect_synthetic_dense_trace(config: SyntheticTraceConfig) -> tuple[Path, ...]:
    _validate_config(config)
    samples = _read_samples(config.dataset_path, config.limit)
    paths: list[Path] = []
    for sample in samples:
        paths.extend(_write_sample_trace(sample, config))
    return tuple(paths)


def load_stagea_trace_record(path: str | Path) -> StageATeacherLabelArtifact:
    record = load_stagea_label_artifact(path)
    oracle_mode = record.cost_metadata.get("oracle_mode")
    if oracle_mode != ORACLE_MODE_DENSE_SEMI_AR:
        raise RecordSchemaError("oracle_mode", ORACLE_MODE_DENSE_SEMI_AR, str(oracle_mode))
    return record


def inspect_trace(paths: Sequence[str | Path]) -> TraceInspection:
    if not paths:
        raise RecordSchemaError("trace paths", "non-empty", "empty")
    records = tuple(load_stagea_trace_record(path) for path in paths)
    modes = {str(record.cost_metadata.get("oracle_mode")) for record in records}
    if len(modes) != 1:
        raise RecordSchemaError("oracle_mode", "single trace mode", ",".join(sorted(modes)))
    trace_hashes = tuple(str(record.cost_metadata.get("trace_hash")) for record in records)
    return TraceInspection(
        decision_count=len(records),
        oracle_mode=records[0].cost_metadata["oracle_mode"],
        paths=tuple(str(Path(path)) for path in paths),
        trace_hashes=trace_hashes,
        records=records,
    )


def _write_sample_trace(sample: DatasetSample, config: SyntheticTraceConfig) -> tuple[Path, ...]:
    prompt_ids = _prompt_token_ids(sample.prompt)
    response_ids = _synthetic_response_ids(sample, config)
    trace_hash = _trace_hash(sample, prompt_ids, response_ids, config)
    input_ids = torch.tensor((*prompt_ids, *response_ids), dtype=torch.long)
    draft = SyntheticTraceDraft(sample=sample, config=config, input_ids=input_ids, trace_hash=trace_hash)
    total_blocks = (config.max_new_tokens + config.block_length - 1) // config.block_length
    paths: list[Path] = []
    for block_index in range(total_blocks):
        block_start = block_index * config.block_length
        block_end = min(block_start + config.block_length, config.max_new_tokens)
        if block_start >= block_end:
            continue
        span = BlockSpan(block_index=block_index, start=block_start, end=block_end)
        record = _record_for_block(draft, span)
        path = config.out_dir / f"{sample.sample_id}-{trace_hash[:12]}-block-{block_index:04d}.pt"
        save_stagea_label_artifact(record, path)
        paths.append(path)
    return tuple(paths)


def _record_for_block(draft: SyntheticTraceDraft, span: BlockSpan) -> StageATeacherLabelArtifact:
    decoded_positions = tuple(range(0, span.start))
    mask_positions = tuple(range(span.end, draft.config.max_new_tokens))
    state = StageAFrameState(
        prompt_length=_prompt_len(draft.input_ids, draft.config),
        response_length=draft.config.max_new_tokens,
        active_block_start=span.start,
        active_block_end=span.end,
        decoded_positions=decoded_positions,
        mask_positions=mask_positions,
        block_index=span.block_index,
        total_blocks=max((draft.config.max_new_tokens + draft.config.block_length - 1) // draft.config.block_length, 1),
        decision_step=1,
    )
    decision = build_stagea_decision(state)
    if not decision.candidates:
        raise RecordSchemaError("candidate_positions", "non-empty response non-active candidates", "empty")
    utility_raw = _utility_raw(draft.config.num_layers, decision.candidate_positions)
    return StageATeacherLabelArtifact(
        sample_id=draft.sample.sample_id,
        dataset_name=draft.config.dataset_path.stem,
        split="test",
        model_name="synthetic-semi-ar",
        decoding_config_hash=_config_hash(draft.config),
        input_ids=draft.input_ids,
        prompt_len=state.prompt_length,
        block_index=span.block_index,
        decision_step=1,
        candidate_scope=decision.candidate_scope.value,
        candidate_positions=tuple(
            StageACandidatePosition(position=candidate.position, region=candidate.region.value)
            for candidate in decision.candidates
        ),
        protected_prompt_positions=torch.arange(0, state.prompt_length, dtype=torch.long),
        protected_active_positions=torch.tensor(
            tuple(range(state.prompt_length + span.start, state.prompt_length + span.end)),
            dtype=torch.long,
        ),
        decision_protocol=StageADecisionProtocol(),
        horizon_events=_horizon_events(draft.input_ids, state.prompt_length, span),
        layer_indices=tuple(range(draft.config.num_layers)),
        teacher_name="dense_trace",
        utility_raw=utility_raw,
        utility_normalized=torch.softmax(utility_raw, dim=1),
        observed_mask=torch.ones_like(utility_raw, dtype=torch.bool),
        valid_layer_flags=torch.ones(draft.config.num_layers, dtype=torch.bool),
        raw_scale_summary=_raw_scale_summary(utility_raw),
        cost_metadata={
            "oracle_mode": ORACLE_MODE_DENSE_SEMI_AR,
            "backend": "synthetic",
            "trace_hash": draft.trace_hash,
            "uses_gold_teacher_input": False,
            "uses_physical_kv_deletion": False,
        },
        coverage_metadata={"observed_fraction": 1.0},
    )


def _validate_config(config: SyntheticTraceConfig) -> None:
    if not config.dataset_path.exists():
        raise RecordSchemaError("dataset", "existing JSONL path", str(config.dataset_path))
    for name, value in (
        ("limit", config.limit),
        ("max_new_tokens", config.max_new_tokens),
        ("block_length", config.block_length),
        ("num_layers", config.num_layers),
    ):
        if value <= 0:
            raise RecordSchemaError(name, "positive integer", str(value))
    if config.max_new_tokens <= config.block_length:
        raise RecordSchemaError("max_new_tokens", "> block_length", str(config.max_new_tokens))


def _read_samples(dataset_path: Path, limit: int) -> tuple[DatasetSample, ...]:
    samples: list[DatasetSample] = []
    with dataset_path.open(encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if len(samples) >= limit:
                break
            line = line.strip()
            if line:
                samples.append(DatasetSample(sample_id=f"sample-{row_index:06d}", prompt=_prompt_from_jsonl(line)))
    if not samples:
        raise RecordSchemaError("dataset", "at least one JSONL row", "empty")
    return tuple(samples)


def _prompt_from_jsonl(line: str) -> str:
    payload = json.loads(line)
    if not isinstance(payload, dict):
        raise RecordSchemaError("dataset row", "JSON object", type(payload).__name__)
    prompt = payload.get("question", payload.get("problem", payload.get("prompt", "")))
    if not isinstance(prompt, str) or not prompt:
        raise RecordSchemaError("dataset prompt", "non-empty string question/problem/prompt", type(prompt).__name__)
    return prompt


def _prompt_token_ids(prompt: str) -> tuple[int, ...]:
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return tuple(10 + value for value in digest[: min(len(digest), 12)])


def _synthetic_response_ids(sample: DatasetSample, config: SyntheticTraceConfig) -> tuple[int, ...]:
    seed = hashlib.sha256(f"{config.seed}:{sample.sample_id}:{sample.prompt}".encode("utf-8")).digest()
    return tuple(100 + ((seed[index % len(seed)] + index * 17) % 900) for index in range(config.max_new_tokens))


def _horizon_events(
    input_ids: torch.Tensor,
    prompt_len: int,
    span: BlockSpan,
) -> tuple[StageAHorizonEvent, ...]:
    return tuple(
        StageAHorizonEvent(
            position=prompt_len + position,
            token_id=int(input_ids[prompt_len + position]),
            event_step=position - span.start + 1,
        )
        for position in range(span.start, span.end)
    )


def _utility_raw(num_layers: int, candidate_positions: Iterable[int]) -> torch.Tensor:
    positions = tuple(candidate_positions)
    rows = [[float((layer + 1) * (index + 1) + position % 7) for index, position in enumerate(positions)] for layer in range(num_layers)]
    return torch.tensor(rows, dtype=torch.float32)


def _raw_scale_summary(values: torch.Tensor) -> dict[str, float]:
    return {"min": float(values.min()), "max": float(values.max()), "mean": float(values.mean())}


def _trace_hash(
    sample: DatasetSample,
    prompt_ids: tuple[int, ...],
    response_ids: tuple[int, ...],
    config: SyntheticTraceConfig,
) -> str:
    payload = json.dumps(
        {
            "sample_id": sample.sample_id,
            "prompt_ids": prompt_ids,
            "response_ids": response_ids,
            "max_new_tokens": config.max_new_tokens,
            "block_length": config.block_length,
            "seed": config.seed,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _config_hash(config: SyntheticTraceConfig) -> str:
    return hashlib.sha256(f"{config.max_new_tokens}:{config.block_length}:{config.seed}".encode("utf-8")).hexdigest()


def _prompt_len(input_ids: torch.Tensor, config: SyntheticTraceConfig) -> int:
    return int(input_ids.numel() - config.max_new_tokens)
